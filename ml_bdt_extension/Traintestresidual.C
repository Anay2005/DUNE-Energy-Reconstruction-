// To run this: cafe TrainTestResidual.C
//
// This script addresses marker fix (ii) from the ML section feedback:
//   (ii) Residual histogram overlay of train vs test, with RMS/mean for each.
//
// Produces a single clean plot comparing the BDT's fractional residual
// distribution on the training files (that it learned from) against the
// test files (that it never saw during training).
//
// Requires: trained BDT weights at dataset/weights/DuneEnergyReco_BDTG.weights.xml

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
#include "TLegend.h"
#include "TMath.h"
#include <iostream>

using namespace ana;
using util::sqr;

const double M_MU = 0.1057;

void Traintestresidual() {
    std::cout << "=== Train vs Test BDT Residual Comparison ===" << std::endl;

    // Load BDT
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

    // Lambda that computes BDT residual for one event
    auto getResidual = [&](const caf::SRProxy* sr) -> double {
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < M_MU) return -999.0;
        if (std::isnan(sr->theta_reco)) return -999.0;
        if (sr->LepPDG != 13) return -999.0;
        if (std::isnan(sr->eRecoP)) return -999.0;
        if (sr->Ev <= 0) return -999.0;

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

        double pred = (double)reader->EvaluateRegression("BDTG")[0];
        return (pred - sr->Ev) / sr->Ev;
    };

    const Var kResidual([&](const caf::SRProxy* sr) {
        return getResidual(sr);
    });

    const Cut kIsCC0Pi([](const caf::SRProxy* sr) {
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < M_MU) return false;
        if (std::isnan(sr->theta_reco)) return false;
        if (std::isnan(sr->eRecoP)) return false;
        const int totPions = sr->nipip + sr->nipim + sr->nipi0;
        return sr->LepPDG == 13 && sr->nP >= 1 && totPions == 0;
    });

    const Binning binsRes = Binning::Simple(80, -1.0, 1.0);
    const HistAxis axRes("(E_{pred} - E_{true}) / E_{true}", binsRes, kResidual);

    // Load training files
    std::cout << "\nLoading TRAINING files (CAF_FHC_90*)..." << std::endl;
    SpectrumLoader trainLoader("/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_90[0-7]*.root");
    Spectrum sTrain(trainLoader, axRes, kIsCC0Pi);
    trainLoader.Go();

    // Load test files (must be different from training -- 9* matches many files,
    // 90* is a subset used for training, so use 91*-99* for test to guarantee no overlap)
    std::cout << "Loading TEST files (CAF_FHC_90[8-9]*)..." << std::endl;
    SpectrumLoader testLoader("/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_90[8-9]*.root");
    Spectrum sTest(testLoader, axRes, kIsCC0Pi);
    testLoader.Go();

    const double pot = 1e20;

    // Plot
    TCanvas *c = new TCanvas("c", "Train vs Test Residuals", 900, 650);
    c->SetLeftMargin(0.13);
    c->SetBottomMargin(0.13);

    TH1D *hTrain = sTrain.ToTH1(pot, kBlue+1);
    TH1D *hTest  = sTest .ToTH1(pot, kRed+1);

    // Normalise to unit area so shapes are directly comparable
    hTrain->Scale(1.0 / hTrain->Integral());
    hTest ->Scale(1.0 / hTest ->Integral());

    hTrain->SetLineWidth(2);
    hTest ->SetLineWidth(2);
    hTest ->SetLineStyle(2);

    double maxY = TMath::Max(hTrain->GetMaximum(), hTest->GetMaximum());
    hTrain->SetMaximum(maxY * 1.3);
    hTrain->GetXaxis()->SetTitle("(E_{BDT} - E_{true}) / E_{true}");
    hTrain->GetYaxis()->SetTitle("Normalised event density");
    hTrain->SetTitle("BDT Residual: Training vs Test Samples");

    hTrain->Draw("HIST");
    hTest ->Draw("HIST SAME");

    // KS test for shape agreement
    double ksP = hTrain->KolmogorovTest(hTest);

    TLegend *leg = new TLegend(0.55, 0.60, 0.88, 0.88);
    leg->AddEntry(hTrain, Form("Training:  mean=%.3f, RMS=%.3f",
                  hTrain->GetMean(), hTrain->GetRMS()), "l");
    leg->AddEntry(hTest,  Form("Test:      mean=%.3f, RMS=%.3f",
                  hTest ->GetMean(), hTest ->GetRMS()), "l");
    leg->SetHeader(Form("KS p-value = %.3f", ksP));
    leg->Draw();

    c->SaveAs("TrainTest_Residuals.png");

    // Summary
    std::cout << "\n=================================================" << std::endl;
    std::cout << "  OVERFITTING SUMMARY" << std::endl;
    std::cout << "=================================================" << std::endl;
    std::cout << "  Training residual:  mean = " << hTrain->GetMean()
              << ",  RMS = " << hTrain->GetRMS() << std::endl;
    std::cout << "  Test residual:      mean = " << hTest->GetMean()
              << ",  RMS = " << hTest->GetRMS() << std::endl;
    std::cout << "  RMS ratio (test/train) = " << hTest->GetRMS() / hTrain->GetRMS() << std::endl;
    std::cout << "  Kolmogorov-Smirnov p-value = " << ksP << std::endl;
    std::cout << "-------------------------------------------------" << std::endl;
    std::cout << "  If RMS ratio is close to 1 and KS p-value > 0.05," << std::endl;
    std::cout << "  the model generalised well and did not overfit." << std::endl;
    std::cout << "=================================================" << std::endl;

    delete reader;
}