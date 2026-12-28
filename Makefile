PY ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
SANDBOX_REPLICAS ?= 4
LOCAL_SANDBOX_PORT ?= 8080
LOCAL_EDA_BIN ?= $(HOME)/homebrew/bin

# Load repo-local .env (see .env.example) for make targets.
ifneq (,$(wildcard .env))
include .env
export
endif

.PHONY: data data-ray internal-benchmark sandbox-build sandbox-up sandbox-scale sandbox-local serve serve-teacher \
        train-sft sft-merge train-mopd train-pipeline opd-audit train-opsd-local \
        bailian-opd-plan bailian-opd-submit train-opd train-grpo train-dapo train-grpo-pro train-sft-pro \
        ray-sft ray-grpo ray-dapo ray-opd cluster-up cluster-down eval dashboard telemetry-up test lint format typecheck smoke smoke-open100 site-dashboard

data:
	$(PY) -m rtlcodingagent.data.ingest
	$(PY) -m rtlcodingagent.data.normalize
	$(PY) -m rtlcodingagent.data.deduplicate
	$(PY) -m rtlcodingagent.data.annotate
	$(PY) -m rtlcodingagent.data.align_ports
	$(PY) -m rtlcodingagent.data.verify_dual_sim_equivalence
	$(PY) -m rtlcodingagent.data.split
	$(PY) -m rtlcodingagent.data.grade_difficulty
	$(PY) -m rtlcodingagent.data.teacher_sft
	$(PY) -m rtlcodingagent.data.build_sft_train_set
	$(PY) -m rtlcodingagent.data.build_rl_task_pool

data-ray:
	bash deploy/ray/job.sh rtlcodingagent.data.ray_data_funnel

internal-benchmark:
	$(PY) -m rtlcodingagent.data.internal_benchmark

sandbox-build:
	docker build -t rtlcodingagent/sim:0.1 -f rtlcodingagent/sandbox/Dockerfile .

sandbox-up:
	docker compose -f deploy/sandbox/compose.yml up -d --scale sandbox=$(SANDBOX_REPLICAS)

sandbox-scale:
	docker compose -f deploy/sandbox/compose.yml up -d --scale sandbox=$(SANDBOX_REPLICAS)

# Native local sandbox (no Docker): uses cocotb from .venv and iverilog/verilator/yosys/sta from homebrew.
# Start with: make sandbox-local  (optionally LOCAL_SANDBOX_PORT=8081 SANDBOX_PROM_PORT=9101)
sandbox-local:
	PATH="$(CURDIR)/.venv/bin:$(LOCAL_EDA_BIN):$(PATH)" $(PY) -m uvicorn rtlcodingagent.sandbox.server:app --host 127.0.0.1 --port $(LOCAL_SANDBOX_PORT)

serve:
	bash rtlcodingagent/serve/launch_vllm.sh

serve-teacher:
	bash rtlcodingagent/serve/launch_teacher.sh

# MOPD is optional post-RL model merging; default pipeline is single-model SFT -> RL.
MOPD_ENABLED ?= false

grade-difficulty:
	$(PY) -m rtlcodingagent.data.grade_difficulty

grade-difficulty-local:
	DIFFICULTY_LOCAL_TEST=1 $(PY) -m rtlcodingagent.data.grade_difficulty --local-test

teacher-sft:
	$(PY) -m rtlcodingagent.data.teacher_sft

teacher-sft-plan:
	$(PY) -m rtlcodingagent.data.teacher_sft --dry-run

# QLoRA SFT on Qwen3.5-9B (ms-swift); verl entrypoints use the MiMo fork github.com/XiaomiMiMo/verl
train-sft:
	bash rtlcodingagent/train/swift_sft.sh

sft-merge:
	$(PY) -m swift.cli.export --model Qwen/Qwen3.5-9B --adapters artifacts/ckpt/sft-qlora --merge_lora true --output_dir artifacts/ckpt/sft

train-pipeline:
	$(MAKE) train-sft
	$(MAKE) sft-merge
	$(MAKE) train-grpo

train-mopd:
	@if [ "$(MOPD_ENABLED)" = "true" ] || [ "$(MOPD_ENABLED)" = "1" ]; then \
		$(PY) -m verl.trainer.main_ppo --config rtlcodingagent/train/configs/opd.yaml; \
	else \
		echo "MOPD disabled by default (MOPD_ENABLED=$(MOPD_ENABLED)); default pipeline is SFT -> RL. Enable with 'make train-mopd MOPD_ENABLED=true'."; \
	fi

train-opd: train-mopd

opd-audit:
	$(PY) -m rtlcodingagent.train.on_policy_distillation

train-opsd-local:
	$(PY) -m rtlcodingagent.train.opsd_local

bailian-opd-plan:
	$(PY) -m rtlcodingagent.train.bailian_opd --dry-run

bailian-opd-submit:
	$(PY) -m rtlcodingagent.train.bailian_opd --submit

train-grpo:
	@echo "Launching verl GRPO with rtlcodingagent/train/configs/grpo.yaml"
	$(PY) -m verl.trainer.main_ppo --config-path $(CURDIR)/rtlcodingagent/train/configs --config-name grpo

train-dapo:
	$(PY) -m verl.trainer.main_ppo --config-path $(CURDIR)/rtlcodingagent/train/configs --config-name dapo

train-grpo-pro:
	$(PY) -m verl.trainer.main_ppo --config-path $(CURDIR)/rtlcodingagent/train/configs --config-name grpo_pro

train-sft-pro:
	SFT_MODE=full MODEL=XiaomiMiMo/MiMo-V2.6-Pro bash rtlcodingagent/train/swift_sft.sh

ray-sft:
	ray job submit --address "$${RAY_ADDRESS:-http://127.0.0.1:8265}" --no-wait -- bash rtlcodingagent/train/swift_sft.sh

ray-grpo:
	bash deploy/ray/job.sh verl.trainer.main_ppo --config-path rtlcodingagent/train/configs --config-name grpo

ray-dapo:
	bash deploy/ray/job.sh verl.trainer.main_ppo --config-path rtlcodingagent/train/configs --config-name dapo

ray-opd:
	@if [ "$(MOPD_ENABLED)" = "true" ] || [ "$(MOPD_ENABLED)" = "1" ]; then \
		bash deploy/ray/job.sh verl.trainer.main_ppo --config rtlcodingagent/train/configs/opd.yaml; \
	else \
		echo "MOPD disabled by default; skipping ray MOPD job (MOPD_ENABLED=$(MOPD_ENABLED))."; \
	fi

cluster-up:
	kubectl apply -f deploy/ray/cluster.yaml

cluster-down:
	kubectl delete -f deploy/ray/cluster.yaml

eval:
	$(PY) -m rtlcodingagent.eval.pass_at_k_reporter --suites verilogeval rtllm cvdp --gate artifacts/eval/baseline.json

dashboard:
	streamlit run rtlcodingagent/dashboard/app.py

telemetry-up:
	docker compose -f rtlcodingagent/telemetry/compose.yml up -d

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .
format:
	$(PY) -m ruff format .

typecheck:
	$(PY) -m mypy

# Local smoke episode (docs/smoke-test.md): golden-patch tier by default, pure
# CPU. SMOKE_WITH_MODEL=1 runs one 9B rollout (needs SMOKE_MODEL_BASE_URL and
# `make sandbox-up`); --live-sandbox replays the golden patch on the live tools.
smoke:
	$(PY) -m rtlcodingagent.harness.smoke_episode_runner --profile data/smoke/smoke_profile.yaml

smoke-open100:
	$(PY) -m rtlcodingagent.harness.smoke_episode_runner --profile data/smoke/open100_profile.yaml

site-dashboard: smoke
	$(PY) -c "from rtlcodingagent.harness.smoke_dashboard import write_site_dashboard; write_site_dashboard()"
