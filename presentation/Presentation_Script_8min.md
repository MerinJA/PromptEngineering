# Oral Presentation Script — 5-Page Format (8 Minutes + 4 Minutes Q&A)

> **Format:** 8 minutes (~1.5 min per page) + 4 minutes Q&A  
> **Venue:** Monday, December 14, 3:00 PM — Room 324, Accelerator ICT Convergence Building  
> **Slides:** `Final_Presentation_DOA_PVO.pptx` (Speaker Notes are also embedded inside each slide)

---

## Page 1 — Introduction (~1 min 15 s)
Good afternoon everyone. Today I present my final project on **Predictive Dynamic Obstacle Avoidance for Autonomous UAVs**, based on the 2026 **DOA-PVO** algorithm by Liang et al.

To understand the problem intuitively, imagine crossing a busy street: you don't just look at where a car is *right now*—you look at where it *will be* in 2 seconds.  
A simple **Reactive** drone only looks at where an obstacle is at the current instant. Because it ignores motion, it often reacts too late and has to swerve at the last second.  
In contrast, **DOA-PVO** estimates the obstacle's speed and predicts its path 2 seconds ahead, allowing the drone to curve smoothly around danger before it arrives.  
My goal is to reproduce this core mechanism in a clean 2D simulation and verify whether prediction truly improves safety.

---

## Page 2 — Related Works & What We Solved (~1 min 30 s)
Here is how our project fits into existing research:
1. **Liang et al. (2023)** combined LiDAR and VFH for *static* obstacles—effective for walls, but it does not predict moving targets.
2. **Xu et al. (2025)** used intention prediction with MPC—very accurate, but computationally heavy.
3. **Liu & Wang (2026)** applied Deep Reinforcement Learning with temporal LiDAR (~91.9% success), which requires extensive training.

**What we solved:**
- First, we built a lightweight, interpretable **2D reproduction of DOA-PVO (Liang et al., 2026)** without heavy RL or fuzzy controllers.
- Second, we used **AI agents and structured prompts** to audit our simulation code against the research protocol. That audit caught and fixed three hidden biases:
  1. We renamed a mislabeled `"VO"` baseline to `"Reactive"` so we never claim to beat full Velocity Obstacles.
  2. We removed an unfair analytical velocity oracle and replaced it with **noisy position measurements ($\sigma = 0.03\text{ m}$)** and **finite-difference velocity estimation**.
  3. We removed cherry-picked best-case plots in favor of unbiased random sampling.

---

## Page 3 — Proposed Method (~1 min 30 s)
Our simplified DOA-PVO method works in **four intuitive steps** every $0.1$ seconds:
1. **Observe:** Measure the obstacle's position with realistic Gaussian noise ($\sigma = 0.03\text{ m}$).
2. **Estimate:** Compute its velocity from the last two noisy measurements.
3. **Predict:** Project **10 "ghost" danger circles** every $0.2\text{ s}$ for the next **2.0 seconds**.
4. **Steer:** Choose the smoothest candidate velocity (up to $1.45\text{ m/s}$) that moves toward the goal while avoiding all predicted circles.

In one rule: the **Reactive** baseline checks collision against **1 circle** (where the obstacle is NOW), whereas **DOA-PVO** checks against **10 predicted circles** (where it will be over the next 2 seconds). Both methods face the exact same random seeds and physical limits.

---

## Page 4 — Experiment & Results (~2 min 15 s)
Let's look at the results in two parts:
- **On the left (3 Fixed Scenarios):**  
  In *Lateral Crossing* (S1) and *Double Crossing* (S3), the solid blue DOA-PVO path anticipates the crossing early and widens the minimum safety clearance from **1.26 m to 2.03 m** (+0.77 m) and from **0.59 m to 1.63 m** (+1.04 m).  
  In *Oscillating Trajectory* (S2), both methods get around **0.56 m**—an honest finding showing that linear extrapolation cannot predict rapid reversals without a Kalman filter.
- **On the right (60 Random Scenarios, `seed=1748992333`):**  
  Across 60 randomized crossings, DOA-PVO boosts goal-reaching success from **76.7% to 93.3%** (**+16.7 percentage points**) and increases mean safety clearance from **0.18 m to 1.49 m** (**+1.31 m**).  
  As shown in the orange card, this safety comes with a clear **trade-off**: DOA-PVO takes wider detours (**16.2 m vs. 10.2 m** on average), proving our results are physically authentic.

---

## Page 5 — Conclusion (~1 min 15 s)
To conclude, three key takeaways:
1. **Prediction works:** Looking just 2 seconds ahead boosts success by +16.7% and adds +1.31 m of safety clearance.
2. **Honest trade-off:** Safety requires longer detours (+6 m on average), and linear prediction has limits on rapid oscillations (S2).
3. **AI-verified rigor:** AI code auditing ensured fair perception, accurate terminology, and 100% reproducible results.

As next steps, adding an **Extended Kalman Filter (EKF)** would improve predictions on nonlinear oscillations, and validating in **3D PX4/Gazebo** with real obstacle datasets would bridge the gap to physical drone flights.

Thank you for your attention! I am ready for your questions.
