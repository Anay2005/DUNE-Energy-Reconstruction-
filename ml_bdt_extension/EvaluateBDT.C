// To run this: cafe EvaluateBDT.C
// Make sure you have run TrainEnergyBDT.C first so the .xml weights exist!

#include "CAFAna/Core/SpectrumLoader.h"
#include "CAFAna/Core/Spectrum.h"
#include "CAFAna/Core/Binning.h"
#include "CAFAna/Core/Var.h"
#include "CAFAna/Vars/Vars.h"
#include "StandardRecord/SRProxy.h"

// TMVA Headers for reading the trained model
#include "TMVA/Reader.h"

#include "TCanvas.h"
#include "TH1.h"
#include "TLegend.h"
#include "TMath.h"
#include <iostream>

using namespace ana;
using util::sqr;

// Physical Constants
const double M_P = 0.938; 
const double M_N = 0.939; 
const double M_MU = 0.106; 
const double E_B = 0.028; 

// Kinematic QE Formula
double QEFormula(double Emu, double cosmu) {
  double pmu2 = sqr(Emu) - sqr(M_MU);
  if (pmu2 < 0) return -999.0; 
  
  const double pmu = sqrt(pmu2);
  const double num = sqr(M_P) - sqr(M_N - E_B) - sqr(M_MU) + 2 * (M_N - E_B) * Emu;
  const double denom = 2 * (M_N - E_B - Emu + pmu * cosmu);
  
  if (denom == 0) return -999.0; 
  return num/denom;
}

void EvaluateBDT() {
    std::cout << "Loading Trained BDT Model..." << std::endl;

    // =========================================================
    // 1. SET UP THE TMVA READER
    // =========================================================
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

    // =========================================================
    // 2. DEFINE CAFAna VARIABLES
    // =========================================================
    
    const Var kBDTEnergy([&](const caf::SRProxy* sr) {
        // The "Bouncer at the door"
        if (std::isnan(sr->Ev_reco) || sr->Ev_reco <= 0.) return -999.0;
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < 0.106) return -999.0;
        if (std::isnan(sr->theta_reco)) return -999.0;
        if (sr->LepPDG != 13) return -999.0;
        
        if (std::isnan(sr->eRecoP)) return -999.0;

        fMuonE = sr->Elep_reco;
        fMuonAngle = sr->theta_reco;
        
        double pmu2 = sqr(fMuonE) - sqr(0.106);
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
    });

    const Var kEQE([](const caf::SRProxy* sr) { return QEFormula(sr->Elep_reco, cos(sr->theta_reco)); });
    
    const Var kConservedEReco([](const caf::SRProxy* sr) {
        // The "Bouncer at the door"
        if (std::isnan(sr->Ev_reco) || sr->Ev_reco <= 0.) return -999.0;
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < 0.106) return -999.0;
        if (std::isnan(sr->eRecoP)) return -999.0;
        
        double Emu = sr->Elep_reco;
        double protonKE = sr->eRecoP;
        return Emu + protonKE + M_P - M_N + E_B;
    });

    const Cut kIsCC0Pi([](const caf::SRProxy* sr) {
        // The "Bouncer at the door"
        if (std::isnan(sr->Ev_reco) || sr->Ev_reco <= 0.) return false;
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < 0.106) return false;
        if (std::isnan(sr->theta_reco)) return false;
        
        const int totPions = sr->nipip + sr->nipim + sr->nipi0;
        return sr->LepPDG == 13 && sr->nP >= 1 && totPions == 0;
    });

    // =========================================================
    // 3. FILL SPECTRA AND DRAW
    // =========================================================
    const Binning binsE = Binning::Simple(40, 0, 10);
    const HistAxis axTrue("Neutrino Energy (GeV)", binsE, kTrueEnergy);
    const HistAxis axBDT("Neutrino Energy (GeV)", binsE, kBDTEnergy);
    const HistAxis axQE("Neutrino Energy (GeV)", binsE, kEQE);
    const HistAxis axCalo("Neutrino Energy (GeV)", binsE, kConservedEReco);

    // FIX: Using the NDLAr dataset!
    const std::string NDLAR_FHC = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_9*.root";
    SpectrumLoader loader(NDLAR_FHC);

    Spectrum sTrue(loader, axTrue, kIsCC0Pi);
    Spectrum sBDT(loader, axBDT, kIsCC0Pi);
    Spectrum sQE(loader, axQE, kIsCC0Pi);
    Spectrum sCalo(loader, axCalo, kIsCC0Pi);

    loader.Go();
    const double pot = 1e20;

    TCanvas *c1 = new TCanvas("c1", "ML vs Analytic", 800, 600);
    
    TH1D *hTrue = sTrue.ToTH1(pot, kBlack);
    TH1D *hBDT = sBDT.ToTH1(pot, kMagenta+2);
    TH1D *hQE = sQE.ToTH1(pot, kRed+1);
    TH1D *hCalo = sCalo.ToTH1(pot, kOrange+1);

    hTrue->SetLineWidth(3);
    hBDT->SetLineWidth(3); hBDT->SetLineStyle(2); 
    hQE->SetLineWidth(2);
    hCalo->SetLineWidth(2);

    double maxH = hTrue->GetMaximum();
    maxH = TMath::Max(maxH, hBDT->GetMaximum());
    maxH = TMath::Max(maxH, hQE->GetMaximum());
    maxH = TMath::Max(maxH, hCalo->GetMaximum());
    
    hTrue->SetMaximum(maxH * 1.2);
    hTrue->SetTitle("BDT Energy Reconstruction vs Analytic Formulas (CC0#pi)");

    hTrue->Draw("HIST");
    hCalo->Draw("HIST SAME");
    hQE->Draw("HIST SAME");
    hBDT->Draw("HIST SAME");

    TLegend *leg = new TLegend(0.55, 0.65, 0.9, 0.9);
    leg->AddEntry(hTrue, "True Energy", "l");
    leg->AddEntry(hBDT, "ML BDT Prediction", "l");
    leg->AddEntry(hQE, "QE Formula", "l");
    leg->AddEntry(hCalo, "Calorimetric Formula", "l");
    leg->Draw();

    c1->SaveAs("BDT_Comparison.png");
}