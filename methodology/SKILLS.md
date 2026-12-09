# Neuron agentic development skills in the loop

Install once per campaign host ([aws-neuron/neuron-agentic-development](https://github.com/aws-neuron/neuron-agentic-development)):

```bash
scripts/install_skills.sh        # pip install + deploy-neuron-agentic-development-to-claude
```

Writing and documentation skills work without hardware. Debugging, profiling,
analysis and porting skills need a Trainium instance.

| Loop step | Skill / agent | Use it for |
|---|---|---|
| Phase 0: plan | `neuron-parallelism-planner` | TP/CP and bucket candidates with an analytic entitlement model; cross-check `usmith entitle` |
| Phase 0 and 2: entitle | `neuron-hardware-entitlement` | per-operator TE/HBM floors and HBM attribution of a deployed graph (the baselines) |
| 1: measure (baselines) | `neuron-framework-profiling-vllm-neuron`, `neuron-framework-profile-analysis-vllm-neuron` | device and system traces of vllm-neuron; bottleneck class (compute, collective, host) |
| 1: measure (engine) | `neuron-nki-profiling` | capture NEFF+NTFF for a step or kernel |
| 1-2: query | `neuron-nki-profile-querying`, `neuron-explorer-profile-schema` | SQL over the profile tables: per-engine bounds, idle gaps, DMA bytes, per-node times |
| 4: write | `neuron-nki-writing` | new and specialized NKI kernels (read the language-constraint reference first) |
| 4: fix | `neuron-nki-debugging` | compilation errors (NCC codes) |
| 4: look up | `neuron-nki-docs` | NKI APIs: scheduling, collectives, ISA, architecture |
| 5: gate | `neuron-framework-equivalence` | hierarchical equivalence (HF vs engine) when the logit gate fails and you need to localize |
| whole loop | `neuron-nki-profile-analysis-agent`, `neuron-framework-optimization-agent` | autonomous sub-loops a subagent can run for one direction |

What µSmith adds on top of these skills is the campaign structure: a fixed goal,
an explicit step program the agents own end to end, entitlement-driven proposals,
gates, and the TACTICS log that carries lessons across iterations and campaigns.
