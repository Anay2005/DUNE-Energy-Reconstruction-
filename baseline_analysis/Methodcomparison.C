// To run this: cafe MethodComparison.C
//
// This script addresses marker fixes (i), (iv), and (vi) from the ML section feedback:
//   (i)  Produces the BDT comparison plot with x-axis restricted to 0-10 GeV
//        and explicit axis labels.
//   (iv) Runs calorimetric, QE, and BDT methods on IDENTICAL events in a single
//        event loop, then computes per-event RMS and bias in true-energy bins.
//   (vi) Produces a residual distribution restricted to the physics range
//        (true E in [1, 5] GeV) to check whether regression-to-the-mean affects
//        the in-beam events or only rare outliers.
//
// Requires: trained BDT weights at dataset/weights/DuneEnergyReco_BDTG.weights.xml
// Input: ND-LAr CC0pi test files (never seen during training)

#include "CAFAna/Core/SpectrumLoader.h"
#include "CAFAna/Core/Spectrum.h"
#include "CAFAna/Core/Binning.h"
#include "CAFAna/Core/Var.h"
#include "CAFAna/Vars/Vars.h"
#include "CAFAna/Cuts/TruthCuts.h"
#include "StandardRecord/SRProxy.h"

#include "TMVA/Reader.h"

#include "TCanvas.h"
#include "TH1.h"
#include "TH2.h"
#include "TLegend.h"
#include "TLatex.h"
#include "TMath.h"
#include "TStyle.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm> // Added for std::max

using namespace ana;
using util::sqr;

// Physical constants
const double M_P  = 0.9383;
const double M_N  = 0.9396;
const double M_MU = 0.1057;
const double E_B  = 0.028;

// QE kinematic formula
double QEFormula(double Emu, double cosmu) {
    double pmu2 = sqr(Emu) - sqr(M_MU);
    if (pmu2 < 0) return -999.0;
    const double pmu = sqrt(pmu2);
    const double num = sqr(M_P) - sqr(M_N - E_B) - sqr(M_MU) + 2 * (M_N - E_B) * Emu;
    const double denom = 2 * (M_N - E_B - Emu + pmu * cosmu);
    if (denom == 0) return -999.0;
    return num / denom;
}

void Methodcomparison() {
    std::cout << "=== Method Comparison on Identical Events ===" << std::endl;

    // ------------------------------------------------------------------
    // Load the trained BDT model
    // ------------------------------------------------------------------
    TMVA::Reader* reader = new TMVA::Reader("!Color:!Silent");

    float fMuonE, fMuonAngle, fMuonPt, fRecoP, fTotalHad, fFracP, fFracPi;

    reader->AddVariable("MuonE", &fMuonE);
    reader->AddVariable("MuonAngle", &fMuonAngle);
    reader->AddVariable("MuonPt", &fMuonPt);
    reader->AddVariable("RecoP", &fRecoP);
    reader->AddVariable("TotalHad", &fTotalHad);
    reader->AddVariable("FracP", &fFracP);
    reader->AddVariable("FracPi", &fFracPi);

    reader->BookMVA("BDTG", "dataset/weights/DuneEnergyReco_BDTG.weights.xml");

    // ------------------------------------------------------------------
    // Lambda: compute the BDT prediction for a given event by filling the
    // TMVA reader's variables. Returns -999 for events that fail quality cuts.
    // ------------------------------------------------------------------
    auto getBDT = [&](const caf::SRProxy* sr) -> double {
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < M_MU) return -999.0;
        if (std::isnan(sr->theta_reco)) return -999.0;
        if (sr->LepPDG != 13) return -999.0;
        if (std::isnan(sr->eRecoP)) return -999.0;

        fMuonE = sr->Elep_reco;
        fMuonAngle = sr->theta_reco;

        double pmu2 = sqr(fMuonE) - sqr(M_MU);
        fMuonPt = (pmu2 > 0) ? sqrt(pmu2) * sin(fMuonAngle) : 0.0;

        fRecoP = sr->eRecoP;

        float piPlus  = std::isnan(sr->eRecoPip) ? 0.0 : sr->eRecoPip;
        float piMinus = std::isnan(sr->eRecoPim) ? 0.0 : sr->eRecoPim;
        float pi0     = std::isnan(sr->eRecoPi0) ? 0.0 : sr->eRecoPi0;
        float recoPi  = piPlus + piMinus + pi0;

        float recoN     = std::isnan(sr->eRecoN) ? 0.0 : sr->eRecoN;
        float recoOther = std::isnan(sr->eRecoOther) ? 0.0 : sr->eRecoOther;

        fTotalHad = fRecoP + recoPi + recoN + recoOther;
        fFracP  = (fTotalHad > 0) ? (fRecoP / fTotalHad) : 0.0;
        fFracPi = (fTotalHad > 0) ? (recoPi / fTotalHad) : 0.0;

        return (double)reader->EvaluateRegression("BDTG")[0];
    };

    // ------------------------------------------------------------------
    // CC0pi cut applied identically to all three methods so they see the
    // same events (no muon above rest mass -> event rejected for all).
    // ------------------------------------------------------------------
    const Cut kIsCC0Pi([](const caf::SRProxy* sr) {
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < M_MU) return false;
        if (std::isnan(sr->theta_reco)) return false;
        if (std::isnan(sr->eRecoP)) return false;   // same cut for all methods
        const int totPions = sr->nipip + sr->nipim + sr->nipi0;
        return sr->LepPDG == 13 && sr->nP >= 1 && totPions == 0;
    });

    // ------------------------------------------------------------------
    // Prediction variables (one per method)
    // ------------------------------------------------------------------
    const Var kCaloPred([](const caf::SRProxy* sr) {
        return sr->Elep_reco + sr->eRecoP + M_P - M_N + E_B;
    });

    const Var kQEPred([](const caf::SRProxy* sr) {
        return QEFormula(sr->Elep_reco, cos(sr->theta_reco));
    });

    const Var kBDTPred([&](const caf::SRProxy* sr) {
        return getBDT(sr);
    });

    // Fractional residuals: (E_pred - E_true) / E_true
    const Var kCaloRes([](const caf::SRProxy* sr) {
        double pred = sr->Elep_reco + sr->eRecoP + M_P - M_N + E_B;
        if (sr->Ev <= 0) return -999.0;
        return (pred - sr->Ev) / sr->Ev;
    });

    const Var kQERes([](const caf::SRProxy* sr) {
        double pred = QEFormula(sr->Elep_reco, cos(sr->theta_reco));
        if (pred == -999.0 || sr->Ev <= 0) return -999.0;
        return (pred - sr->Ev) / sr->Ev;
    });

    const Var kBDTRes([&](const caf::SRProxy* sr) {
        double pred = getBDT(sr);
        if (pred == -999.0 || sr->Ev <= 0) return -999.0;
        return (pred - sr->Ev) / sr->Ev;
    });

    // ------------------------------------------------------------------
    // Binning
    // ------------------------------------------------------------------
    const Binning binsE     = Binning::Simple(50, 0, 10);    // 0-10 GeV, 200 MeV bins
    const Binning binsRes   = Binning::Simple(80, -1.0, 1.0); // fractional residual

    const HistAxis axTrue("True Neutrino Energy $E_{\\nu}^{true}$ (GeV)", binsE, kTrueEnergy);
    const HistAxis axCalo ("Calorimetric Reconstructed $E_{\\nu}^{reco}$ (GeV)", binsE, kCaloPred);
    const HistAxis axQE   ("QE-Formula Reconstructed $E_{\\nu}^{reco}$ (GeV)",  binsE, kQEPred);
    const HistAxis axBDT  ("BDT Predicted $E_{\\nu}^{reco}$ (GeV)",            binsE, kBDTPred);

    const HistAxis axResCalo("$(E_{reco}-E_{true})/E_{true}$", binsRes, kCaloRes);
    const HistAxis axResQE  ("$(E_{reco}-E_{true})/E_{true}$", binsRes, kQERes);
    const HistAxis axResBDT ("$(E_{reco}-E_{true})/E_{true}$", binsRes, kBDTRes);

    // 2D: residual vs true energy (used later to extract per-bin RMS/bias)
    const Binning bins2DTrue = Binning::Simple(10, 0.5, 5.5);   // 5 bins of 1 GeV each
    const HistAxis ax2DTrue("True Energy (GeV)", bins2DTrue, kTrueEnergy);
    const HistAxis ax2DResCalo("residual", binsRes, kCaloRes);
    const HistAxis ax2DResQE  ("residual", binsRes, kQERes);
    const HistAxis ax2DResBDT ("residual", binsRes, kBDTRes);

    // ------------------------------------------------------------------
    // Run the event loop ONCE -- all spectra are filled from the same events
    // ------------------------------------------------------------------
    const std::string NDLAR_TEST = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_9*.root";
    SpectrumLoader loader(NDLAR_TEST);

    Spectrum sTrue (loader, axTrue,  kIsCC0Pi);
    Spectrum sCalo (loader, axCalo,  kIsCC0Pi);
    Spectrum sQE   (loader, axQE,    kIsCC0Pi);
    Spectrum sBDT  (loader, axBDT,   kIsCC0Pi);

    Spectrum sResCalo(loader, axResCalo, kIsCC0Pi);
    Spectrum sResQE  (loader, axResQE,   kIsCC0Pi);
    Spectrum sResBDT (loader, axResBDT,  kIsCC0Pi);

    Spectrum s2DCalo(loader, ax2DResCalo, ax2DTrue, kIsCC0Pi);
    Spectrum s2DQE  (loader, ax2DResQE,   ax2DTrue, kIsCC0Pi);
    Spectrum s2DBDT (loader, ax2DResBDT,  ax2DTrue, kIsCC0Pi);

    loader.Go();
    const double pot = 1e20;

    // ==================================================================
    // PLOT 1: Energy spectrum comparison on identical events (FIX i)
    // X-axis truncated to 0-10 GeV with explicit axis labels.
    // ==================================================================
    TCanvas *c1 = new TCanvas("c1", "Spectrum Comparison", 900, 650);
    c1->SetLeftMargin(0.13);
    c1->SetBottomMargin(0.13);

    TH1D *hTrue = sTrue.ToTH1(pot, kBlack);
    TH1D *hCalo = sCalo.ToTH1(pot, kOrange+1);
    TH1D *hQE   = sQE  .ToTH1(pot, kRed+1);
    TH1D *hBDT  = sBDT .ToTH1(pot, kMagenta+2);

    for (auto h : {hTrue, hCalo, hQE, hBDT}) h->SetLineWidth(2);
    hBDT->SetLineStyle(2);

    // FIX APPLIED HERE: std::max
    double maxY = std::max({hTrue->GetMaximum(), hCalo->GetMaximum(),
                            hQE->GetMaximum(),   hBDT->GetMaximum()});
    hTrue->SetMaximum(maxY * 1.25);
    hTrue->GetXaxis()->SetRangeUser(0., 10.);   // explicit x-axis range
    hTrue->GetXaxis()->SetTitle("Neutrino Energy (GeV)");
    hTrue->GetYaxis()->SetTitle("Events per 0.2 GeV");
    hTrue->SetTitle("Energy Reconstruction Comparison (CC0#pi, ND-LAr, test events only)");

    hTrue->Draw("HIST");
    hCalo->Draw("HIST SAME");
    hQE  ->Draw("HIST SAME");
    hBDT ->Draw("HIST SAME");

    TLegend *leg1 = new TLegend(0.58, 0.68, 0.88, 0.88);
    leg1->AddEntry(hTrue, "True E_{#nu} (GENIE)",          "l");
    leg1->AddEntry(hCalo, "Calorimetric (E_{#mu}+T_{p}+E_{b})", "l");
    leg1->AddEntry(hQE,   "QE kinematic formula",          "l");
    leg1->AddEntry(hBDT,  "BDT prediction",                "l");
    leg1->Draw();

    c1->SaveAs("Comparison_Spectra.png");

    // ==================================================================
    // PLOT 2: Residual overlay - all three methods on IDENTICAL events
    // (FIX iv, shape comparison)
    // ==================================================================
    TCanvas *c2 = new TCanvas("c2", "Residual Overlay", 900, 650);
    c2->SetLeftMargin(0.13);
    c2->SetBottomMargin(0.13);

    TH1D *hResCalo = sResCalo.ToTH1(pot, kOrange+1);
    TH1D *hResQE   = sResQE  .ToTH1(pot, kRed+1);
    TH1D *hResBDT  = sResBDT .ToTH1(pot, kMagenta+2);

    // Normalise to unit area to compare shapes, not event counts
    hResCalo->Scale(1.0 / hResCalo->Integral());
    hResQE  ->Scale(1.0 / hResQE  ->Integral());
    hResBDT ->Scale(1.0 / hResBDT ->Integral());

    for (auto h : {hResCalo, hResQE, hResBDT}) h->SetLineWidth(2);
    hResBDT->SetLineStyle(2);

    // FIX APPLIED HERE: std::max
    double maxRes = std::max({hResCalo->GetMaximum(),
                              hResQE->GetMaximum(),
                              hResBDT->GetMaximum()});
    hResCalo->SetMaximum(maxRes * 1.3);
    hResCalo->GetXaxis()->SetTitle("(E_{reco} - E_{true}) / E_{true}");
    hResCalo->GetYaxis()->SetTitle("Normalised event density");
    hResCalo->SetTitle("Fractional Residuals on Identical CC0#pi Events");

    hResCalo->Draw("HIST");
    hResQE  ->Draw("HIST SAME");
    hResBDT ->Draw("HIST SAME");

    TLegend *leg2 = new TLegend(0.58, 0.60, 0.88, 0.88);
    leg2->AddEntry(hResCalo, Form("Calo: mean=%.3f, RMS=%.3f",
                   hResCalo->GetMean(), hResCalo->GetRMS()), "l");
    leg2->AddEntry(hResQE,   Form("QE:   mean=%.3f, RMS=%.3f",
                   hResQE->GetMean(),   hResQE->GetRMS()),   "l");
    leg2->AddEntry(hResBDT,  Form("BDT:  mean=%.3f, RMS=%.3f",
                   hResBDT->GetMean(),  hResBDT->GetRMS()),  "l");
    leg2->Draw();

    c2->SaveAs("Comparison_Residuals.png");

    // ==================================================================
    // PLOT 3: Per-bin RMS and bias (FIX iv, numerical)
    // Project the 2D (residual, true E) histogram into slices of true E
    // and compute mean (bias) and RMS in each slice for each method.
    // ==================================================================
    TH2 *h2Calo = s2DCalo.ToTH2(pot);
    TH2 *h2QE   = s2DQE  .ToTH2(pot);
    TH2 *h2BDT  = s2DBDT .ToTH2(pot);

    std::cout << "\n=================================================================" << std::endl;
    std::cout << "  PER-BIN RESIDUAL STATISTICS ON IDENTICAL EVENTS" << std::endl;
    std::cout << "=================================================================" << std::endl;
    std::cout << "  True-E bin   |    Calo (bias,RMS)   |    QE (bias,RMS)    |    BDT (bias,RMS)" << std::endl;
    std::cout << "-----------------------------------------------------------------" << std::endl;

    // TH2 structure: x-axis = residual, y-axis = true E
    // For each true-E bin, project onto x to get the residual distribution.
    TH1D *hBiasCalo = new TH1D("hBiasCalo", "", 5, 0.5, 5.5);
    TH1D *hBiasQE   = new TH1D("hBiasQE",   "", 5, 0.5, 5.5);
    TH1D *hBiasBDT  = new TH1D("hBiasBDT",  "", 5, 0.5, 5.5);
    TH1D *hRMSCalo  = new TH1D("hRMSCalo",  "", 5, 0.5, 5.5);
    TH1D *hRMSQE    = new TH1D("hRMSQE",    "", 5, 0.5, 5.5);
    TH1D *hRMSBDT   = new TH1D("hRMSBDT",   "", 5, 0.5, 5.5);

    for (int ib = 1; ib <= 5; ++ib) {
        double eLow  = ib - 0.5;
        double eHigh = ib + 0.5;

        // Project the 2D histograms onto the residual axis for this true-E slice.
        // With TH2 where x=residual, y=trueE, we use y bins ib*2-1 to ib*2 (we have 10 y-bins of 0.5 GeV).
        int yLow  = ib * 2 - 1;
        int yHigh = ib * 2;

        TH1D *projC = h2Calo->ProjectionX(Form("pC_%d", ib), yLow, yHigh);
        TH1D *projQ = h2QE  ->ProjectionX(Form("pQ_%d", ib), yLow, yHigh);
        TH1D *projB = h2BDT ->ProjectionX(Form("pB_%d", ib), yLow, yHigh);

        double mC = projC->GetMean(), rC = projC->GetRMS();
        double mQ = projQ->GetMean(), rQ = projQ->GetRMS();
        double mB = projB->GetMean(), rB = projB->GetRMS();

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "  [" << eLow << ", " << eHigh << "] GeV  |  "
                  << "(" << std::setw(6) << mC << "," << std::setw(6) << rC << ")  |  "
                  << "(" << std::setw(6) << mQ << "," << std::setw(6) << rQ << ")  |  "
                  << "(" << std::setw(6) << mB << "," << std::setw(6) << rB << ")"
                  << std::endl;

        hBiasCalo->SetBinContent(ib, mC);  hRMSCalo->SetBinContent(ib, rC);
        hBiasQE  ->SetBinContent(ib, mQ);  hRMSQE  ->SetBinContent(ib, rQ);
        hBiasBDT ->SetBinContent(ib, mB);  hRMSBDT ->SetBinContent(ib, rB);
    }
    std::cout << "=================================================================" << std::endl;

    // Draw a summary plot: bias vs true-E bin, and RMS vs true-E bin
    TCanvas *c3 = new TCanvas("c3", "Per-bin Statistics", 1200, 500);
    c3->Divide(2, 1);

    c3->cd(1);
    hBiasCalo->SetLineColor(kOrange+1); hBiasCalo->SetLineWidth(2);
    hBiasQE  ->SetLineColor(kRed+1);    hBiasQE  ->SetLineWidth(2);
    hBiasBDT ->SetLineColor(kMagenta+2); hBiasBDT->SetLineWidth(2); hBiasBDT->SetLineStyle(2);
    hBiasCalo->GetXaxis()->SetTitle("True E_{#nu} bin (GeV)");
    hBiasCalo->GetYaxis()->SetTitle("Bias = <(E_{reco}-E_{true})/E_{true}>");
    hBiasCalo->SetTitle("Bias vs True Energy");
    hBiasCalo->SetMinimum(-0.8); hBiasCalo->SetMaximum(0.4);
    hBiasCalo->Draw("HIST");
    hBiasQE  ->Draw("HIST SAME");
    hBiasBDT ->Draw("HIST SAME");
    auto leg3a = new TLegend(0.6, 0.7, 0.88, 0.88);
    leg3a->AddEntry(hBiasCalo, "Calorimetric", "l");
    leg3a->AddEntry(hBiasQE,   "QE formula",   "l");
    leg3a->AddEntry(hBiasBDT,  "BDT",          "l");
    leg3a->Draw();

    c3->cd(2);
    hRMSCalo->SetLineColor(kOrange+1); hRMSCalo->SetLineWidth(2);
    hRMSQE  ->SetLineColor(kRed+1);    hRMSQE  ->SetLineWidth(2);
    hRMSBDT ->SetLineColor(kMagenta+2); hRMSBDT->SetLineWidth(2); hRMSBDT->SetLineStyle(2);
    hRMSCalo->GetXaxis()->SetTitle("True E_{#nu} bin (GeV)");
    hRMSCalo->GetYaxis()->SetTitle("RMS of fractional residual");
    hRMSCalo->SetTitle("Resolution vs True Energy");
    hRMSCalo->SetMinimum(0); hRMSCalo->SetMaximum(0.6);
    hRMSCalo->Draw("HIST");
    hRMSQE  ->Draw("HIST SAME");
    hRMSBDT ->Draw("HIST SAME");
    auto leg3b = new TLegend(0.6, 0.7, 0.88, 0.88);
    leg3b->AddEntry(hRMSCalo, "Calorimetric", "l");
    leg3b->AddEntry(hRMSQE,   "QE formula",   "l");
    leg3b->AddEntry(hRMSBDT,  "BDT",          "l");
    leg3b->Draw();

    c3->SaveAs("Comparison_BinStats.png");

    // ==================================================================
    // PLOT 4: Physics-range residuals (FIX vi)
    // Restrict to events with true E in [1, 5] GeV (the DUNE beam core)
    // to see whether regression-to-the-mean affects the in-beam events
    // or only rare outliers above ~5 GeV.
    // ==================================================================

    // Build a restricted residual spectrum: only fill if 1 < E_true < 5
    const Cut kInBeamRange = kIsCC0Pi && Cut([](const caf::SRProxy* sr) {
        return sr->Ev > 1.0 && sr->Ev < 5.0;
    });

    SpectrumLoader loader2(NDLAR_TEST);
    Spectrum sBDTResIn (loader2, axResBDT,  kInBeamRange);
    Spectrum sCaloResIn(loader2, axResCalo, kInBeamRange);
    Spectrum sQEResIn  (loader2, axResQE,   kInBeamRange);
    loader2.Go();

    TCanvas *c4 = new TCanvas("c4", "In-Range Residuals", 900, 650);
    c4->SetLeftMargin(0.13);
    c4->SetBottomMargin(0.13);

    TH1D *hBDTIn  = sBDTResIn .ToTH1(pot, kMagenta+2);
    TH1D *hCaloIn = sCaloResIn.ToTH1(pot, kOrange+1);
    TH1D *hQEIn   = sQEResIn  .ToTH1(pot, kRed+1);

    hBDTIn ->Scale(1.0 / hBDTIn ->Integral());
    hCaloIn->Scale(1.0 / hCaloIn->Integral());
    hQEIn  ->Scale(1.0 / hQEIn  ->Integral());

    for (auto h : {hBDTIn, hCaloIn, hQEIn}) h->SetLineWidth(2);
    hBDTIn->SetLineStyle(2);

    // FIX APPLIED HERE: std::max
    double maxIn = std::max({hBDTIn->GetMaximum(), hCaloIn->GetMaximum(), hQEIn->GetMaximum()});
    hCaloIn->SetMaximum(maxIn * 1.3);
    hCaloIn->GetXaxis()->SetTitle("(E_{reco} - E_{true}) / E_{true}");
    hCaloIn->GetYaxis()->SetTitle("Normalised event density");
    hCaloIn->SetTitle("Residuals for events with 1 GeV < E_{true} < 5 GeV (physics range)");

    hCaloIn->Draw("HIST");
    hQEIn  ->Draw("HIST SAME");
    hBDTIn ->Draw("HIST SAME");

    TLegend *leg4 = new TLegend(0.55, 0.60, 0.88, 0.88);
    leg4->AddEntry(hCaloIn, Form("Calo: mean=%.3f, RMS=%.3f",
                   hCaloIn->GetMean(), hCaloIn->GetRMS()), "l");
    leg4->AddEntry(hQEIn,   Form("QE:   mean=%.3f, RMS=%.3f",
                   hQEIn->GetMean(),   hQEIn->GetRMS()),   "l");
    leg4->AddEntry(hBDTIn,  Form("BDT:  mean=%.3f, RMS=%.3f",
                   hBDTIn->GetMean(),  hBDTIn->GetRMS()),  "l");
    leg4->Draw();

    c4->SaveAs("Comparison_InBeamResiduals.png");

    std::cout << "\n=== DONE ===" << std::endl;
    std::cout << "Output files:" << std::endl;
    std::cout << "  Comparison_Spectra.png          (Fix i: 0-10 GeV, labelled)" << std::endl;
    std::cout << "  Comparison_Residuals.png        (Fix iv: overlay on same events)" << std::endl;
    std::cout << "  Comparison_BinStats.png         (Fix iv: per-bin bias and RMS)" << std::endl;
    std::cout << "  Comparison_InBeamResiduals.png  (Fix vi: in-beam residuals only)" << std::endl;

    delete reader;
}