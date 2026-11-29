# gsp-lab-robomimic

A [Policy Trace Lab](https://github.com/Praneeth-Suresh/robot-policy) task pack for the Robomimic
Can, Square and Lift tasks. It registers the `robomimic` task under the `gsp_lab.tasks` entry point
and wraps the unmodified research scripts in `Robomimic/` of the repository.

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
