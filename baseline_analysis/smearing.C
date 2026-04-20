// To run this, type: cafe smearing.C
// (Note: Removed --stride 10 so you get the full, high-resolution statistics!)

#include "CAFAna/Core/SpectrumLoader.h"
#include "CAFAna/Core/Spectrum.h"
#include "CAFAna/Core/Binning.h"
#include "CAFAna/Core/Var.h"
#include "CAFAna/Vars/Vars.h"
#include "CAFAna/Cuts/TruthCuts.h"
#include "StandardRecord/SRProxy.h"

#include "TCanvas.h"
#include "TH1.h"
#include "TH2.h"
#include "TPad.h"
#include "TLegend.h"
#include "TLine.h"
#include "TMath.h"
#include <iostream>

// Physical Constants
const double M_P = 0.938; 
const double M_N = 0.939; 
const double M_MU = 0.106; 
const double E_B = 0.028; 

using namespace ana;
using util::sqr;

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

void smearing() {
  // Use Liquid Argon (NDLAr) to ensure we have hadronic data for the Calorimetric formula!
  const std::string NDLAR_FHC = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_9*.root";
  SpectrumLoader loader(NDLAR_FHC);

  // =========================================================
  // 1. THE REALISTIC CUT: CC0pi
  // =========================================================
  const Cut kIsCC0Pi([](const caf::SRProxy* sr) {
      // The "Bouncer at the door": Reject failed detector reconstructions!
      // NOTE: We no longer check Ev_reco because it is often blank in NDLAr files.
      // We only check if the muon is valid!
      if (std::isnan(sr->Elep_reco) || sr->Elep_reco < 0.106) return false;
      if (std::isnan(sr->theta_reco)) return false;

      const int totPions = sr->nipip + sr->nipim + sr->nipi0;
      return sr->LepPDG == 13 && sr->nP >= 1 && totPions == 0;
  });

  // =========================================================
  // 2. DEFINE RECONSTRUCTION VARIABLES
  // =========================================================
  const Var kEQE([](const caf::SRProxy* sr) {
      return QEFormula(sr->Elep_reco, cos(sr->theta_reco));
  });

  const Var kConservedEReco([](const caf::SRProxy* sr) {
      if (std::isnan(sr->eRecoP)) return -999.0; // Underflow protection
      const double Emu = sr->Elep_reco;
      const double protonKE = sr->eRecoP;
      return Emu + protonKE + M_P - M_N + E_B;
  });

  // Fractional Resolution Variables: (Reco - True) / True
  const Var kResQE([](const caf::SRProxy* sr) {
      double reco = QEFormula(sr->Elep_reco, cos(sr->theta_reco));
      if (reco == -999.0) return -999.0;
      return (reco - sr->Ev) / sr->Ev;
  });

  const Var kResCalo([](const caf::SRProxy* sr) {
      if (std::isnan(sr->eRecoP)) return -999.0;
      double reco = sr->Elep_reco + sr->eRecoP + M_P - M_N + E_B;
      return (reco - sr->Ev) / sr->Ev;
  });

  // =========================================================
  // 3. SET UP AXES & SPECTRA (1D and 2D)
  // =========================================================
  const Binning binsE = Binning::Simple(40, 0, 10);
  const Binning binsRes = Binning::Simple(50, -1.0, 1.0);

  const HistAxis axTrue("True Neutrino Energy (GeV)", binsE, kTrueEnergy);
  const HistAxis axEQE("Reconstructed Energy (QE Formula) (GeV)", binsE, kEQE);
  const HistAxis axCalo("Reconstructed Energy (Calorimetric) (GeV)", binsE, kConservedEReco);

  const HistAxis axResQE("(E_{reco} - E_{true}) / E_{true}", binsRes, kResQE);
  const HistAxis axResCalo("(E_{reco} - E_{true}) / E_{true}", binsRes, kResCalo);

  // 2D Spectra (Smearing Matrices): X-axis = Reco, Y-axis = True
  Spectrum sSmearQE(loader, axEQE, axTrue, kIsCC0Pi);
  Spectrum sSmearCalo(loader, axCalo, axTrue, kIsCC0Pi);

  // 1D Spectra (Fractional Resolution)
  Spectrum sResQE(loader, axResQE, kIsCC0Pi);
  Spectrum sResCalo(loader, axResCalo, kIsCC0Pi);

  loader.Go();
  const double pot = 1e20;

  // =========================================================
  // 4. DRAW: SMEARING MATRIX (QE FORMULA)
  // =========================================================
  TCanvas *c1 = new TCanvas("c1", "Smearing Matrix QE", 850, 600);
  c1->SetRightMargin(0.15); // Widen margin for the color bar label
  
  TH2 *hSmearQE = sSmearQE.ToTH2(pot);
  hSmearQE->SetTitle("Smearing Matrix: QE Formula (CC0#pi Sample);Reconstructed Energy (GeV);True Energy (GeV)");
  hSmearQE->GetZaxis()->SetTitle("Events"); // Label the color bar
  hSmearQE->Draw("COLZ"); 
  
  // Draw a perfect y = x diagonal line for reference
  TLine *line = new TLine(0, 0, 10, 10);
  line->SetLineStyle(2); line->SetLineColor(kRed); line->SetLineWidth(2);
  line->Draw();
  c1->SaveAs("Smear_QE.png");

  // =========================================================
  // 5. DRAW: SMEARING MATRIX (CALORIMETRIC)
  // =========================================================
  TCanvas *c2 = new TCanvas("c2", "Smearing Matrix Calo", 850, 600);
  c2->SetRightMargin(0.15); // Widen margin for the color bar label
  
  TH2 *hSmearCalo = sSmearCalo.ToTH2(pot);
  hSmearCalo->SetTitle("Smearing Matrix: Calorimetric (CC0#pi Sample);Reconstructed Energy (GeV);True Energy (GeV)");
  hSmearCalo->GetZaxis()->SetTitle("Events"); // Label the color bar
  hSmearCalo->Draw("COLZ");
  line->Draw(); 
  c2->SaveAs("Smear_Calo.png");

  // =========================================================
  // 6. DRAW: 1D FRACTIONAL RESOLUTION
  // =========================================================
  TCanvas *c3 = new TCanvas("c3", "Fractional Resolution", 800, 600);
  TH1D *hResQE = sResQE.ToTH1(pot, kRed+1);
  TH1D *hResCalo = sResCalo.ToTH1(pot, kOrange+1);
  hResQE->SetLineWidth(2);
  hResCalo->SetLineWidth(2);

  double maxH = TMath::Max(hResQE->GetMaximum(), hResCalo->GetMaximum());
  hResQE->GetYaxis()->SetRangeUser(0, maxH * 1.2);
  hResQE->SetTitle("Fractional Energy Resolution (CC0#pi Sample);(E_{reco} - E_{true}) / E_{true};Events");

  hResQE->Draw("HIST");
  hResCalo->Draw("HIST SAME");

  TLegend *leg = new TLegend(0.65, 0.75, 0.9, 0.9);
  leg->AddEntry(hResQE, "QE Formula", "l");
  leg->AddEntry(hResCalo, "Calorimetric", "l");
  leg->Draw();

  c3->SaveAs("Resolution_1D.png");
}