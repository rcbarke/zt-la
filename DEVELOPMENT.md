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

Our first step was simply writing the Python3 Sionna/Sionna RT infrastructure code. Using our .zip repository, we created code which builds a python3 virtual environment named "wheatley-csi", and installs all of the latest Sionna 2.0.1 dependencies and libraries within it. Note we did not actually build the link layer architecture yet, though we wrote everything needed to begin developing in Sionna.
