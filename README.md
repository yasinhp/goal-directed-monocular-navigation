# Goal-Directed Monocular Navigation for a Micro-Aerial Vehicle in Unknown Indoor Clutter

**[Yasin Hasanpoor](https://yasinhp.github.io)** and **Hamidreza Jafarnejadsani**, SAS Lab, Stevens Institute of Technology

Accepted at **IEEE SoutheastCon 2027**

A small quadrotor flies to a commanded position through an unknown, cluttered room. Its only obstacle sensor is one forward RGB camera: no stereo, no depth camera, no LiDAR and no map.

![A simulated flight through a cluttered room](media/demo.gif)

**[Watch the full demo video (MP4)](media/demo.mp4)**. It introduces our lab quadrotor, the target platform of this work, and then shows 16 flights in a simulated version of our flight lab.

**What you are seeing.** All flights are in simulation and play in real time. They are selected successful flights in lab-style rooms, separate from the 300 evaluation flights in [Results](#results). The simulated physics is that of a smaller, 27 g standard quadrotor. The drone, net, truss and tags in the main view are drawn for display; the onboard view is the simulator image that the method uses, with the goal ring drawn on top. The main view looks the same way as the onboard camera, and the blue wedge marks what that camera sees. The drone can fly sideways, so it does not always move toward what its camera sees; near the end the goal can leave the camera view, but its position is given. As trained, the policy goes round obstacles on the left in every flight shown here. Half of the flights are marked "swapped": there, the same trained policy runs with left and right swapped in its inputs and commands, so it goes round on the right. The 300 evaluation flights use the policy as trained, without swapping.

## How it works

```mermaid
flowchart LR
    A[RGB frame] --> B[Metric depth<br/>Depth Anything V2, frozen]
    B --> C[Fixed calibration<br/>and floor mask]
    C --> D[Five sector<br/>ranges]
    D --> E[Learned policy<br/>PPO, 50-D state]
    D --> F[Short hazard<br/>memory, 1.2 s]
    E --> G[Motion-primitive<br/>planner]
    F --> G
    G --> H[Control-barrier<br/>filter]
    F --> H
    H --> I[Velocity<br/>command]
```

1. **Perception.** A frozen depth network turns each image into metric depth. One offline calibration and a floor mask clean it, and the image is reduced to five ranges, from left to right.
2. **Policy.** A reinforcement-learning policy reads those ranges, the goal vector and the vehicle state, and proposes a body velocity. It never sees raw pixels.
3. **Safety layers.** A short memory keeps obstacles that have just left the view. A motion-primitive planner and a control-barrier filter then correct unsafe commands.

## Results

Cluttered 6 m × 4 m simulated rooms with random obstacles, lighting, textures, and start and goal positions. Each method was flown 300 times: 100 flights for each of the room seeds 101, 202 and 303. "Reached" means within 0.28 m of the goal.

| Method | Reached the goal | Reached it with no contact |
|---|---:|---:|
| Policy trained on raw RGB images | 28.3% | 17.0% |
| Policy with a barrier that treats camera ranges as exact | 61.0% | 52.7% |
| **Ours** | **72.0%** | **64.7%** |

**Known limits.** These are simulation results. The vehicle's own pose is assumed known. Most remaining first contacts (82 of 94) happen outside the camera's horizontal field of view.

## What is in this repository

| Path | Content |
|---|---|
| [`safe_monocular/camera.py`](safe_monocular/camera.py) | Camera geometry and sector bearings |
| [`safe_monocular/depth_error.py`](safe_monocular/depth_error.py) | Range-dependent depth-error model, with a fitting routine |
| [`safe_monocular/hazard_memory.py`](safe_monocular/hazard_memory.py) | Short memory of obstacles that left the camera view |
| [`examples/`](examples/hazard_memory_demo.py) | A small runnable example |
| [`tests/`](tests/test_perception_blocks.py) | Unit tests |
| [`media/`](media) | Demo video |

This is a **partial release**. The planner, the barrier filter, the policy and its weights, and the training and simulation code are not included. For research questions or collaboration, please [open an issue](../../issues) or use the contact details on [my website](https://yasinhp.github.io).

### Try the released part

It needs Python 3.9 or newer and NumPy.

```bash
python examples/hazard_memory_demo.py
```

```bash
python -m unittest discover tests
```

The example flies past a pillar. The live camera ranges lose the pillar at about half a metre, while the memory keeps it until the vehicle has passed:

```text
 time   true gap   live ranges   with memory
1.75 s    0.62 m       0.62 m        0.62 m
2.00 s    0.51 m       3.50 m        0.50 m
2.50 s    0.33 m       3.50 m        0.28 m
3.00 s    0.25 m       3.50 m        0.18 m
```

## Citation

If this work is useful in your research, please cite the paper:

```bibtex
@inproceedings{hasanpoor2027goal,
  title     = {Goal-Directed Monocular Navigation for a Micro-Aerial Vehicle in Unknown Indoor Clutter},
  author    = {Hasanpoor, Yasin and Jafarnejadsani, Hamidreza},
  booktitle = {IEEE SoutheastCon},
  year      = {2027},
  note      = {Accepted}
}
```

## License

Copyright © 2026 the authors. All rights reserved. You may read the code and run it to evaluate the work. Please ask before you reuse, modify or redistribute the code or the media.

## Acknowledgments

This work is partially supported by the U.S. Army (DEVCOM) and the NVIDIA Academic Grant Program. The simulation uses [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones), and depth comes from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
