#!/usr/bin/env bash
# Install AWS Neuron agentic development skills/agents for Claude Code on the campaign host.
# https://github.com/aws-neuron/neuron-agentic-development
set -euo pipefail
pip install --upgrade neuron-agentic-development --extra-index-url https://pip.repos.neuron.amazonaws.com \
  || { git clone --depth 1 https://github.com/aws-neuron/neuron-agentic-development.git /tmp/nad && pip install /tmp/nad; }
deploy-neuron-agentic-development-to-claude
echo "Installed. Skills used by the loop are listed in methodology/SKILLS.md"
