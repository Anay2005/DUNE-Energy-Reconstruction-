// To run this, type: cafe  Exercise1.C
// To use only a fraction of the input files (e.g. 1 in 20), type: cafe --stride 20 Exercise1.C

#include "CAFAna/Core/SpectrumLoader.h"
#include "CAFAna/Core/Spectrum.h"
#include "CAFAna/Core/Binning.h"
#include "CAFAna/Core/Var.h"

#include "CAFAna/Vars/Vars.h"
#include "CAFAna/Cuts/TruthCuts.h"

#include "StandardRecord/SRProxy.h"

#include "TCanvas.h"
#include "TH1.h"
#include "TPad.h"
#include "TLegend.h"

#include <iostream>

using namespace ana;

void Exercise1()
{
  // Input CAF samples
  const std::string NDGAR_FHC = "/scratch/dune/DuneSchool/CAFs/NDGAr/CAF_FHC_90*.root"; 
  const std::string NDGAR_RHC = "/scratch/dune/DuneSchool/CAFs/NDGAr/CAF_RHC_90*.root"; 
  const std::string NDLAR_FHC = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_90*.root"; 
  const std::string NDLAR_RHC = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_RHC_90*.root"; // Fixed typo here
  
  // SWITCHED to RHC (Reverse Horn Current -> Antineutrino Mode)
  SpectrumLoader loader(NDGAR_FHC);

  const Binning binsEnergy = Binning::Simple(40, 0, 10);
  const HistAxis axTrue("True neutrino energy (GeV)", binsEnergy, kTrueEnergy);


  // DEFINE THE SPECTRA (The Physics Cuts)
  
  // The Main Signal: Muon Neutrino
  Spectrum sTrueENumu(loader, axTrue, kIsNumuCC && !kIsAntiNu);  

  // Contamination 1: Anti-Muon Neutrino
  Spectrum sTrueENumubar(loader, axTrue, kIsNumuCC && kIsAntiNu); 

  // Contamination 2: Electron Neutrino
  Spectrum sTrueENue(loader, axTrue, kIsBeamNue && !kIsAntiNu);

  // Contamination 3: Anti-Electron Neutrino
  Spectrum sTrueENuebar(loader, axTrue, kIsBeamNue && kIsAntiNu);

  // Go fetch the data!
  loader.Go();

  const double pot = 1e20;


  // 2. DRAWING THE HISTOGRAMS
  TCanvas *canvas = new TCanvas("c1", "Beam Contamination", 800, 600);
  
  // We draw the largest one first so the Y-axis scales correctly.
  // CHANGED "HIST" to "E" to draw statistical error bars
  TH1D *hTrueENumu = sTrueENumu.ToTH1(pot, kBlue);
  hTrueENumu->SetLineWidth(2);
  hTrueENumu->Draw("E"); 

  TH1D *hTrueENumubar = sTrueENumubar.ToTH1(pot, kBlue, 7); // 7 = dashed
  hTrueENumubar->SetLineWidth(2);
  hTrueENumubar->Draw("E SAME"); 
  
  TH1D *hTrueENue = sTrueENue.ToTH1(pot, kRed); // Solid Red
  hTrueENue->SetLineWidth(2);
  hTrueENue->Draw("E SAME");

  TH1D *hTrueENuebar = sTrueENuebar.ToTH1(pot, kRed, 7); // Dashed Red
  hTrueENuebar->SetLineWidth(2);
  hTrueENuebar->Draw("E SAME");
  
  
  // AESTHETICS & LEGEND
  gPad->SetLogy(false); // Log scale is crucial because contamination is tiny compared to signal

  auto legend = new TLegend(0.7, 0.65, 0.9, 0.9); 
  legend->SetHeader("RHC Beam Components", "C"); 
  legend->AddEntry(hTrueENumubar, "#bar{#nu}_{#mu}", "l");
  legend->AddEntry(hTrueENue, "#nu_{e}", "l");
  legend->AddEntry(hTrueENuebar, "#bar{#nu}_{e}", "l");
  legend->Draw();
  
  // Changed output file name so it doesn't overwrite your FHC plot
  canvas->SaveAs("Exercise1_RHC.png"); 
}