# Development Strategy
We will separate this project into the following modular phases, which are mapped in `./scripts`:

1. Environment Setup (Completed)
2. Sionna + Sionna RT Adversarial CSI pipeline development (ILLA, OLLA, SALAD, and all offline channel models) (in progress)
3. Wheatley-CSI Dataset Generation
4. Attack Success Rate Analysis
5. Zero-Trust CSI Verifier AD Training
6. Zero-Trust CSI Verifier AD Evaluation (Offline)
7. PPO-ZT-LA Training
8. PPO-ZT-LA Evalution (Offline)
9. Online Sionna-RK standup (requires DGX Spark or Jetson Orin)
10. Figure Generator for Paper

Our .zip repo already has a modular code design which stubs all required software architecture. It is paramount to remain organized throughout this project, and iteratively test each piece as we develop in an Agile framework.

## Phase 1
Our first step was simply writing the Python3 Sionna/Sionna RT infrastructure code. Using our .zip repository, we created code which builds a python3 virtual environment named "wheatley-csi", and installs all of the latest Sionna 2.0.1 dependencies and libraries within it. Note we did not actually build the link layer architecture yet, though we wrote everything needed to begin developing in Sionna.

## Phase 2
We are working on implementing the Closing the Loop paper. See Development.MD within the attached repository for the broader development strategy. Let's now work on implementing Phase 2. Note we have broken DSP pipeline generation and dataset generation logic in two so we can first establish the Sionna infra code we will use to generate data, then separate our ablation logic. We should adhere to the paper as closely as possible, using the modular file structure of our repository. 

For Phase 2, note that we have Sionna's source code and SALAD's source code available via the third-party subdirectory. I've copied those repositories here. Our implementations within closing-the-loop need to be as faithful as possible.

Sionna 2.0.1 has a expert level tutorial titled "Sionna SYS meets Sionna RT". My thought was that we could follow the architecture explained here to implement our link adaptation test harness. Do note that per the paper, we need to break the measured channel state from the observed channel state (x and x hat) for spoofing. 

Devise a strategy to implement and test our Sionna + Sionna RT Adversarial CSI pipeline development (ILLA, OLLA, SALAD, and all offline channel models) as a link adaptation test harness, which we will use to generate our dataset in phase 3. 
