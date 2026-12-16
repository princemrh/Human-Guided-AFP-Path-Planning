# Source Code

This directory contains the Python source code implementing the human-guided path-programming framework for robotic automated fiber placement (AFP). The source code is organized into modules covering reference path acquisition, path regularization, robot program generation, robotic execution, and experimental data analysis.

## Directory Structure

| Directory | Description |
|---|---|
| [human_guided_demonstration_and_recording](./human_guided_demonstration_and_recording) | Human-guided reference path demonstration and recording of robot tool-center-point (TCP) poses and joint configurations. |
| [path_regularization](./path_regularization) | Regularization of the recorded reference path based on the designed fiber path, generation of neighboring tow paths, and evaluation of in-plane deviations. |
| [post_processing_robot_program_generation](./post_processing_robot_program_generation) | Post-processing of generated tow paths and preparation of robot-executable placement trajectories. |
| [robot_execution](./robot_execution) | Execution of generated placement trajectories with synchronized tow feeding, cutting, and force-controlled compaction. |
| [data_analysis](./data_analysis) | Processing, visualization, and analysis of experimental data and performance metrics. |

## Framework Workflow

1. Human-guided demonstration and recording
2. Reference path regularization and neighboring tow path generation
3. Path post-processing and robot program generation
4. Robotic automated fiber placement
5. Experimental data analysis

## Usage Notes

The scripts should be used according to the workflow described above. Robot communication settings, input and output paths, process parameters, and hardware-specific configurations should be adjusted according to the user's experimental setup.

Before executing any physical robot motion, verify the generated trajectories, coordinate systems, tool configurations, and safety settings.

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

    classDef step fill:#E8F0FA,stroke:#315B8A,stroke-width:1.5px,color:#17365D;
    class A,B,C,D,E,F step;
```
