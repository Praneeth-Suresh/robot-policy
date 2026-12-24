# gsp-lab-robomimic

A [Policy Trace Lab](https://github.com/Praneeth-Suresh/robot-policy) task pack for the Robomimic
Can, Square and Lift tasks. It registers the `robomimic` task under the `gsp_lab.tasks` entry point
and wraps the research scripts and selectable scene variants in `Robomimic/`.

```bash
pip install .                      # the lab, from the repository root
pip install ./packs/robomimic      # this pack: lists, checks and runs the offline demo
gsp lab tasks list
gsp lab tasks check robomimic
gsp lab demo --task robomimic --out out/robomimic-demo
```

Running the simulator needs the `robomimic` extra, a source checkout (set `GSP_LAB_CHECKOUT` to the
repository root unless the lab is installed with `pip install -e .`), the datasets and the
checkpoints. See `docs/lab/robomimic.md` in the repository for the inspection, the gate
configuration and the limitations.

## Hard conditions and original tasks

The default Robomimic inference task is `can_hard`. The selectable `can_hard` and
`square_hard` conditions reuse the original policy and dataset while shifting the object
placement distribution and adding two seeded, static physical cylinders to the scene.
The original `can`, `square`, and `lift` conditions remain available by name. This is
an environmental shift for the existing low-dimensional policies: the policy observation
does not include the obstacles. These tasks do not provide LIBERO-style language or prove
comparable difficulty.

```bash
gsp run mimic-infer-si                      # can_hard
gsp run mimic-infer-si --task can           # original Can
gsp run mimic-infer-si --task square_hard   # harder Square
gsp run mimic-infer-si --task square        # original Square

gsp lab run --comparison packs/robomimic/configs/comparison_hard_default.json \
  --variant baseline --out out/robomimic-hard/baseline
gsp lab run --comparison packs/robomimic/configs/comparison_hard_default.json \
  --variant candidate --out out/robomimic-hard/candidate
```

The comparison config explicitly lists both hard conditions and seeds 0, 1 and 2.
For original Can, use the preserved `configs/comparison_si_noise.json`. Each lab
trial places clutter from its own seed, includes cylinder geometry in its reset fingerprint,
records that geometry and logs MuJoCo
contacts involving clutter in step `info.physical_contacts`; the outcome summarizes
`physical_contact_steps`. Contacts identify both geoms and may include static scene
geometry, so inspect `other` before interpreting a contact as robot or object collision.
The legacy multi-trial script uses its initial `SEED` for the shared scene and varies
rollout seeds thereafter. It does not record the lab's contact telemetry.

Hard task success has not been established merely by creating the scenes. Reproduce
and inspect the original demonstration before interpreting policy performance. An
earlier documented Can baseline had zero success; re-evaluate it after simulator or
controller changes.
