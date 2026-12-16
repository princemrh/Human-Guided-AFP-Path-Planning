# Human-Guided AFP Path Planning

A Python-based framework for human-guided robot path programming and execution in automated fiber placement (AFP) applications.

## Overview

This repository presents a proof-of-concept human-guided path-programming framework for robotic automated fiber placement. The framework uses physical human guidance to acquire a reference fiber path directly on the mold, reducing the reliance on conventional offline robot programming and work-cell modeling.

The demonstrated reference path is recorded, regularized based on the designed fiber path, and subsequently used to generate neighboring tow paths. The generated paths are post-processed into robot-executable placement trajectories and executed with synchronized tow feeding, cutting, and force-controlled compaction.

The framework is demonstrated through the fabrication of straight-fiber angle-ply and variable-angle-tow (VAT) laminates.

## Key Features

- Human-guided reference path demonstration and recording.
- Acquisition of robot tool-center-point (TCP) poses and joint configurations.
- Reference path regularization based on the designed fiber path.
- Evaluation of in-plane path deviations.
- Neighboring tow path generation.
- Path post-processing and robot program generation.
- Robot execution with synchronized tow feeding, cutting, and force-controlled compaction.
- Experimental data processing, visualization, and performance evaluation.

## Repository Structure

| Directory | Description |
|---|---|
| [src](./src) | Python source code implementing the human-guided AFP framework. |
| [docs](./docs) | Framework documentation and supporting technical materials. |
| [examples](./examples) | Example inputs and implementation cases. |

### Source Code Organization

| Module | Description |
|---|---|
| [human_guided_demonstration_and_recording](./src/human_guided_demonstration_and_recording) | Reference path demonstration and data acquisition. |
| [path_regularization](./src/path_regularization) | Reference path regularization and in-plane deviation evaluation. |
| [post_processing_robot_program_generation](./src/post_processing_robot_program_generation) | Neighboring tow path generation, post-processing, and robot program generation. |
| [robot_execution](./src/robot_execution) | Robot trajectory execution and AFP process control. |
| [data_analysis](./src/data_analysis) | Experimental data processing, analysis, and visualization. |

## Framework Workflow

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 450, "padding": 20, "rankSpacing": 35}, "themeVariables": {"fontSize": "16px"}}}%%
graph TD
    A["Human-Guided Demonstration and Recording"]
    B["Reference Path Regularization"]
    C["Tow Path Generation, Post-Processing,<br/>and Robot Program Generation"]
    D["Robot Execution"]
    E["Data Analysis"]

    A --> B --> C --> D --> E

    classDef step fill:#E8F0FA,stroke:#315B8A,stroke-width:1.5px,color:#17365D;
    class A,B,C,D,E step;
```

## Experimental Platform

The framework was implemented and experimentally demonstrated using the following hardware:

- Universal Robots UR16e collaborative robot.
- Robotiq FT 300 force/torque sensor.
- AFP end-effector with a compaction roller.
- Automated tow feeding and pneumatic cutting mechanisms.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/princemrh/Human-Guided-AFP-Path-Planning.git
cd Human-Guided-AFP-Path-Planning
```

Configure the required Python environment and dependencies according to the scripts being used.

Before running the scripts, configure the following parameters as applicable:

- Robot IP address and communication settings.
- Input and output file paths.
- Mold dimensions and coordinate systems.
- Fiber path geometry and tow width.
- Robot motion and AFP process parameters.

Follow the implementation sequence described in the Framework Workflow section. Additional module descriptions are provided in the [source code directory](./src).

## Safety and Implementation Notes

The source code is provided for research purposes. Hardware-specific parameters, coordinate systems, robot configurations, generated trajectories, and safety settings must be verified before physical robot execution.

The framework demonstrates the feasibility of human-guided path programming for robotic AFP and is not intended to represent an optimized AFP manufacturing process.

## Associated Publication

Publication details and the corresponding DOI will be added when available.

## Citation

If you use this framework or its source code in academic research, please cite the associated publication. Citation information will be provided when available.

## Contact

For questions regarding the framework or its implementation, please contact the repository maintainer.
