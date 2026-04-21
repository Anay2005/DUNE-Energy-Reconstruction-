// To run this, type: cafe TrainEnergyBDT.C

#include "CAFAna/Core/SpectrumLoader.h"
#include "CAFAna/Core/Spectrum.h"
#include "CAFAna/Core/Binning.h"
#include "CAFAna/Core/Var.h"
#include "CAFAna/Vars/Vars.h"
#include "StandardRecord/SRProxy.h"

#include "TFile.h"
#include "TTree.h"
#include "TMVA/Factory.h"
#include "TMVA/DataLoader.h"
#include "TMVA/Tools.h"

#include <iostream>
#include <cmath>

using namespace ana;
using util::sqr;

void train_energy_BDT() {
    std::cout << "Starting BDT training pipeline..." << std::endl;

    TMVA::Tools::Instance();

    // TMVA needs a simple flat TTree to train on. The CAF format is too complex
    // for TMVA to read directly, so we create a temporary ROOT file with a plain
    // TTree that has one branch per feature and one branch for the target (true energy).
    TFile* tempFile = new TFile("temp_ml_data.root", "RECREATE");
    TTree* mlTree = new TTree("mlData", "Machine Learning Training Data");
    mlTree->SetDirectory(tempFile); 

    // These variables will hold the values for each event as we loop through the CAF.
    // "target" is what the BDT tries to predict. "feat" variables are the inputs it uses.
    float target_TrueE;
    float feat_MuonE, feat_MuonAngle, feat_MuonPt;
    float feat_RecoP, feat_RecoPi, feat_TotalHad;
    float feat_FracP, feat_FracPi;

    // Each Branch call creates a column in the TTree and links it to one of the
    // variables above. When we call mlTree->Fill(), the current values of all
    // these variables get written as one row.
    mlTree->Branch("TrueE", &target_TrueE);
    mlTree->Branch("MuonE", &feat_MuonE);
    mlTree->Branch("MuonAngle", &feat_MuonAngle);
    mlTree->Branch("MuonPt", &feat_MuonPt);
    mlTree->Branch("RecoP", &feat_RecoP);
    mlTree->Branch("RecoPi", &feat_RecoPi);
    mlTree->Branch("TotalHad", &feat_TotalHad);
    mlTree->Branch("FracP", &feat_FracP);
    mlTree->Branch("FracPi", &feat_FracPi);

    // This Var is a CAFAna trick: it runs once per event in the CAF file.
    // Instead of making a histogram, we use it to extract features from each
    // event and fill our flat TTree as a side-effect.
    const Var kFillMLTree([&](const caf::SRProxy* sr) {

        // Quality check: reject events where the detector failed to find a muon.
        // A muon physically cannot have less energy than its rest mass (0.106 GeV).
        // If Elep_reco is below this or is NaN, the detector didn't reconstruct a
        // muon track at all, and there's nothing useful we can learn from this event.
        if (std::isnan(sr->Elep_reco) || sr->Elep_reco < 0.106) return 0.0;

        // If the muon angle couldn't be reconstructed, we also can't use this event,
        // because the angle is one of our key features.
        if (std::isnan(sr->theta_reco)) return 0.0;

        // PDG code 13 = muon. This ensures we only train on charged-current muon
        // neutrino interactions, not electron neutrino events or neutral-current events.
        if (sr->LepPDG != 13) return 0.0; 
        
        // the true neutrino energy from GENIE. This is what the BDT
        // will try to predict. It is only available in simulation — in real data
        // this number doesn't exist, which is the whole reason we need reconstruction.
        target_TrueE = sr->Ev;

        // Reconstructed muon energy. This is the most reliable measurement
        // because the muon leaves a long, clean track in liquid argon.
        feat_MuonE = sr->Elep_reco;

        // Feature 2: Muon angle relative to the beam direction.
        feat_MuonAngle = sr->theta_reco;
        
        // Feature 3: Muon transverse momentum. Calculated from the energy and angle.
        // In a perfect two-body CCQE event, the muon and proton should balance in the
        // transverse direction. A large MuonPt suggests missing particles or a non-QE event.
        double pmu2 = sqr(feat_MuonE) - sqr(0.106);
        feat_MuonPt = (pmu2 > 0) ? sqrt(pmu2) * sin(feat_MuonAngle) : 0.0;

        // Feature 4: Reconstructed proton kinetic energy.
        // If the detector missed the proton entirely (it was below the ~40 MeV threshold
        // or went in an undetectable direction), the CAF records NaN. We replace NaN with
        // 0.0 so the BDT can still process the event — and the BDT can learn that
        // "RecoP = 0 usually means the proton was invisible, not that there was no proton."
        feat_RecoP = std::isnan(sr->eRecoP) ? 0.0 : sr->eRecoP;
        
        // Pion energies: same NaN handling. In a CC0pi event there should be no pions,
        // but the detector simulation still records these fields. If the parameterised
        // reconstruction couldn't determine a value, it writes NaN. We replace with 0.0
        // because for CC0pi events, zero pion energy is the expected physical answer.
        float piPlus  = std::isnan(sr->eRecoPip) ? 0.0 : sr->eRecoPip;
        float piMinus = std::isnan(sr->eRecoPim) ? 0.0 : sr->eRecoPim;
        float pi0     = std::isnan(sr->eRecoPi0) ? 0.0 : sr->eRecoPi0;
        feat_RecoPi   = piPlus + piMinus + pi0;

        // Neutron energy: neutrons are neutral and rarely leave visible tracks in liquid
        // argon, so this is often NaN or very small. Replacing NaN with 0.0 is physically
        // reasonable because most neutron energy genuinely is invisible to the detector.
        float recoN     = std::isnan(sr->eRecoN) ? 0.0 : sr->eRecoN;

        // "Other" energy: anything the reconstruction couldn't assign to a specific
        // particle type (nuclear fragments, photons, etc). Often NaN for the same reasons.
        float recoOther = std::isnan(sr->eRecoOther) ? 0.0 : sr->eRecoOther;

        // Total hadronic energy — everything that isn't the muon.
        // This is roughly E_nu minus E_muon, but with missing energy subtracted.
        feat_TotalHad = feat_RecoP + feat_RecoPi + recoN + recoOther;

        // Feature 6: Fraction of hadronic energy carried by protons.
        // In a real CCQE event, nearly all hadronic energy is in the proton (FracP ~ 1).
        // In a resonant event where a pion was produced, protons carry a smaller share.
        // This helps the BDT figure out what kind of interaction it's looking at.
        feat_FracP  = (feat_TotalHad > 0) ? (feat_RecoP / feat_TotalHad) : 0.0;

        // Feature 7: Fraction of hadronic energy carried by pions.
        // High FracPi means this is probably not a CCQE event. The BDT learns to
        // apply a different energy correction for pion-rich vs proton-only events.
        feat_FracPi = (feat_TotalHad > 0) ? (feat_RecoPi / feat_TotalHad) : 0.0;

        // Write all the feature values and the true energy for this event as one row
        // in the flat TTree. This is what TMVA will read during training.
        mlTree->Fill();
        return 1.0; 
    });

    std::cout << "Extracting features from CAFs..." << std::endl;
    
    // We use ND-LAr (liquid argon) files rather than ND-GAr (gas) because ND-LAr
    // provides better calorimetric energy measurements for hadrons. The BDT needs
    // accurate proton and pion energy values as inputs, and liquid argon stops these
    // particles inside the detector so their full energy is measured.
    // Training on 90[0-7]* files; evaluation will use separate 9* files.
    const std::string NDLAR_FHC = "/scratch/dune/DuneSchool/CAFs/NDLAr/CAF_FHC_90[0-7]*.root";
    SpectrumLoader loader(NDLAR_FHC);
    
    // The Spectrum is just a wrapper to make CAFAna call our kFillMLTree Var on every
    // event. We don't actually use the resulting histogram — the real output is the
    // filled mlTree sitting in temp_ml_data.root.
    Spectrum sDummy(loader, HistAxis("Dummy", Binning::Simple(1,0,1), kFillMLTree), kNoCut);
    loader.Go();
    
    std::cout << "Extracted " << mlTree->GetEntries() << " events for training." << std::endl;

    // Now we configure TMVA to train a gradient boosted decision tree on the flat TTree.
    std::cout << "Configuring TMVA..." << std::endl;
    
    // This ROOT file will store diagnostic plots from the training (performance curves,
    // feature importance rankings, etc).
    TFile* mlOutputFile = new TFile("TMVARegression_Output.root", "RECREATE");
    
    // AnalysisType=Regression because we are predicting a continuous number (energy),
    // not classifying events into categories.
    TMVA::Factory* factory = new TMVA::Factory("DuneEnergyReco", mlOutputFile, 
                                               "!V:!Silent:Color:DrawProgressBar:AnalysisType=Regression");
                                               
    TMVA::DataLoader* dataloader = new TMVA::DataLoader("dataset");

    // Register the 7 features the BDT will use as inputs.
    // These must match the branch names in our flat TTree.
    dataloader->AddVariable("MuonE", "Muon Energy", "GeV", 'F');
    dataloader->AddVariable("MuonAngle", "Muon Angle", "rad", 'F');
    dataloader->AddVariable("MuonPt", "Muon Transverse Mom.", "GeV", 'F');
    dataloader->AddVariable("RecoP", "Visible Proton Energy", "GeV", 'F');
    dataloader->AddVariable("TotalHad", "Total Hadronic Energy", "GeV", 'F');
    dataloader->AddVariable("FracP", "Proton Energy Fraction", "", 'F');
    dataloader->AddVariable("FracPi", "Pion Energy Fraction", "", 'F');

    // The target: what the BDT tries to predict.
    dataloader->AddTarget("TrueE", "True Neutrino Energy", "GeV", 'F');

    dataloader->AddRegressionTree(mlTree, 1.0);
    
    // Split the data: 80% for training, 20% held back for testing.
    // The test set lets us check whether the BDT learned real patterns or just
    // memorised the training data (overfitting).
    int nTotal = mlTree->GetEntries();
    int nTrain = nTotal * 0.80; 
    int nTest  = nTotal - nTrain; 
    
    TString splitOpt = Form("nTrain_Regression=%d:nTest_Regression=%d:SplitMode=Random:NormMode=NumEvents:!V", nTrain, nTest);
    dataloader->PrepareTrainingAndTestTree("", splitOpt.Data());

    // Configure the BDT hyperparameters:
    //   NTrees=1000    : build 1000 trees in sequence, each correcting the previous ones' mistakes
    //   MinNodeSize=5% : a leaf must contain at least 5% of events to prevent overfitting on tiny groups
    //   MaxDepth=6     : each tree can ask up to 6 yes/no questions, giving up to 64 leaves per tree
    //   BoostType=Grad : gradient boosting — each new tree is trained on the residual errors
    //   Shrinkage=0.1  : learning rate — each tree's correction is scaled down by 0.1 for stability
    //   nCuts=20       : when finding the best split, try 20 threshold values per feature
    factory->BookMethod(dataloader, TMVA::Types::kBDT, "BDTG",
    "NTrees=1000:MinNodeSize=5%:MaxDepth=6:BoostType=Grad:Shrinkage=0.1:nCuts=20");

    std::cout << "Training the model..." << std::endl;
    factory->TrainAllMethods();
    factory->TestAllMethods();
    factory->EvaluateAllMethods();

    mlOutputFile->Close();
    tempFile->Close(); 
    delete factory;
    delete dataloader;

    std::cout << "\nTraining complete!" << std::endl;
    std::cout << "  Diagnostics: TMVARegression_Output.root" << std::endl;
    std::cout << "  Model weights: dataset/weights/DuneEnergyReco_BDTG.weights.xml" << std::endl;
}