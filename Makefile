.PHONY: verify test pipeline controlled-prospective

verify:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify.ps1

test:
	cd apps/backend && npm.cmd test -- --runInBand
	py -m unittest discover -s tests -v

pipeline:
	py scripts/build_dataset.py --config config/experiment.yaml
	py scripts/extract_features.py --features-config config/features.yaml --input-dir artifacts/datasets --output-dir artifacts/features
	py scripts/train_models.py --features-dir artifacts/features --output-dir artifacts/experiments
	py scripts/generate_figures.py --experiments-dir artifacts/experiments --features-dir artifacts/features --output-dir artifacts/figures

controlled-prospective:
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_controlled_prospective_pipeline.ps1
