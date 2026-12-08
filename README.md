# Process-verified robot task planning with RPent

An independent extension of RPent and AgenticRoboRL for long-horizon simulated manipulation. It monitors task progress during execution and applies early stopping when retries make little progress.

The AgenticRoboRL 9B planner invokes SAM3 segmentation, depth back-projection, and Pi0.5 grasping. Robometer-4B scores progress, and the harness checks for failed localization, stalled progress, and grasp slip or insufficient lift. The final planner variant adds KL-regularized LoRA supervised fine-tuning using 102 selected decision turns from 78 training rollouts.

## Evaluation

The three configurations each ran on the same 39 initial states across Goal-Task, Goal-Swap, Long-Task, and Long-Swap in LIBERO-PRO. The timing metric per success divides the total runtime of all episodes, including failed episodes, by the number of successes.

| Configuration | Successes | Mean episode time | Total runtime per success |
| --- | ---: | ---: | ---: |
| `rl-v006` baseline | 14/39 | 88.7 min | 247.0 min |
| Early stopping | 10/39 | 26.2 min | 102.3 min |
| Early stopping + KL-RFT | 13/39 | 25.6 min | 76.7 min |

Relative to the baseline, the complete configuration reduced mean episode time by 71.2% and run time per success by 68.9%. The paired counts give the success-rate trade-off directly. The baseline used a smaller planner context window, so these numbers describe the configurations as tested. Some evaluation initial states appeared in earlier pilot runs. The result table reports simulation, and SO-101 data collection and migration are separate work.

The [per-episode CSV](results/v3_paired_episodes.csv) includes the complete evaluation, including the final unsuccessful run. [summarize.py](results/summarize.py) computes the table from that CSV.

## Code and reproduction

- `skill_api/` contains the RPent execution hooks and skill-policy interface.
- `verifier/` contains the verifier service, progress gates, failure checks, and calibration.
- `rl_pv/` contains the LoRA trainer and trajectory preparation.
- `configs/`, `eval_suite/`, and `scripts/` contain the evaluation manifests, log analysis, and launch scripts.
- `upstream/` records the exact upstream revisions and the additional files for the evaluated setup.

Run the result summary using Python 3:
```sh
python3 results/summarize.py
```

To recreate the GPU setup, check out [RPent](https://github.com/RLinf/RPent) and [AgenticRoboRL](https://github.com/xinxinliu-ai/AgenticRoboRL) at the revisions in `upstream/`, following their installation guides. Apply the recorded RPent modifications at that revision and copy the additional files into the corresponding source trees. Obtain the original planner, Pi0.5, SAM3, and Robometer checkpoints from their publishers. Install the LIBERO-PRO assets through RPent, then review the model and environment paths in `configs/harness_v3_*.yaml` and `scripts/run_v3_stage.sh`. The archived launcher assumes a dedicated two-GPU host and stops competing model-serving processes during stage changes. The stages used in the completed evaluation are `condA_wave1`, `collect_val`, `collect_train_dual_gpu`, `calibrate_val`, `train_kl_rft`, `condB_wave1`, and `condC_wave1`.

## Credits and license

This project builds on [Harness VLA](https://arxiv.org/abs/2607.08448) ([RPent code](https://github.com/RLinf/RPent)) and [AgenticRoboRL](https://arxiv.org/abs/2610.28589) ([code](https://github.com/xinxinliu-ai/AgenticRoboRL)). The project code and upstream patches are distributed under [Apache 2.0](LICENSE), with attribution in [NOTICE](NOTICE). AI coding agents generated substantial parts of the implementation and documentation.

The model checkpoints and simulator assets are obtained separately under their publishers' terms. The evaluation used AgenticRoboRL's `rl-v006`, [RLinf Pi0.5](https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT), [Meta SAM3](https://huggingface.co/facebook/sam3), and [the LIBERO-tuned Robometer checkpoint](https://huggingface.co/jesbu1/robometer-4b-fft-libero). The public CSV reports this project's own simulation runs.
