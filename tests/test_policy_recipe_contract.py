"""Contract tests only: these fixtures do not claim model training evidence."""

import json
import subprocess

import pytest

from utils.policies.recipe_contract import (
    CONFIGURATIONS,
    CONTRACT_PATH,
    author_recipe,
    load_contract,
    smoke_recipe,
)


def _submodule_pins():
    """Commit of every gitlink under third_party/, as the submodule really is."""
    listing = subprocess.run(
        ["git", "ls-tree", "HEAD", "third_party/"],
        check=True, capture_output=True, text=True,
    ).stdout
    pins = {}
    for line in listing.splitlines():
        meta, path = line.split("\t")
        if meta.startswith("160000 commit "):
            pins[path] = meta.split()[2]
    return pins


def test_every_recipe_names_a_vendored_policy():
    contract = load_contract()
    assert len(CONFIGURATIONS) == len(contract["configurations"])
    assert "memer" not in contract["configurations"]  # MemER trains Qwen3-VL, not a recipe here
    assert not contract["rules"]["lora_in_author_recipes"]
    assert "workspace" not in contract["fetch"]


def test_source_pins_match_the_submodules():
    contract = load_contract()
    pins = _submodule_pins()
    for name, source in contract["sources"].items():
        if "submodule" in source:
            assert source["submodule"] in pins, name
            assert source["revision"] == pins[source["submodule"]], name
        else:
            assert len(source["checkpoint_revision"]) == 40, name


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_author_source_is_pinned_and_smoke_keeps_recipe_unchanged(name):
    contract = load_contract()
    original = author_recipe(name)
    source = contract["sources"][original["source"]]
    assert len(source.get("revision", source.get("checkpoint_revision"))) == 40
    for stage in original["stages"]:
        smoke = smoke_recipe(name, stage=stage, micro_batch=1, context_frames=32)
        assert smoke["smoke_overrides"]["optimizer_steps"] == 3
        assert smoke["author_recipe"] == original
        assert author_recipe(name) == original


def test_robomme_dense_recipe_and_frame_token_budget():
    recipe = author_recipe("robomme_framesamp_modul")
    assert recipe["freeze"] == ["vision encoder"]
    assert "VLM language expert" in recipe["train_dense"]
    assert recipe["schedule"]["warmup_steps"] == 4000
    assert recipe["optimizer"]["weight_decay"] == 0
    assert recipe["ema_decay"] == 0.999
    assert not recipe["paper_proprioception"]
    memory = recipe["memory"]
    assert memory["sampled_frames"] * memory["tokens_per_frame"] == memory["budget"]


def test_hamlet_keeps_the_released_gr00t_memory_stack():
    recipe = author_recipe("hamlet_gr00t")
    assert recipe["source"] == "hamlet"
    assert recipe["stages"] == ["action_sft"]
    assert recipe["memory"] == {
        "moment_tokens": 4,
        "history_observations": 4,
        "memory_transformer_layers": 2,
        "history_stride": 16,
    }
    # The pin has no released contrastive stage; the recipe must not invent trainable groups.
    assert recipe["train_dense_status"].startswith("unresolved")
    assert "backbone_source" not in recipe


def test_memoryvla_keeps_the_fetch_action_adaptation():
    recipe = author_recipe("memoryvla")
    assert recipe["action_horizon"] == 16
    assert recipe["dit"]["width"] == 1024
    assert "13-wide" in recipe["fetch_action_adaptation"]
    assert "channel6" in recipe["fetch_action_adaptation"]


@pytest.mark.parametrize("kwargs", [
    {"stage": "unknown"}, {"stage": "action_sft", "micro_batch": 0},
    {"stage": "action_sft", "micro_batch": True}, {"stage": "action_sft", "context_frames": 0},
])
def test_invalid_smoke_descriptor_is_rejected(kwargs):
    with pytest.raises(ValueError):
        smoke_recipe("hamlet_gr00t", **kwargs)


def test_smoke_api_cannot_override_loss_or_freeze_map():
    with pytest.raises(TypeError):
        smoke_recipe("memoryvla", stage="action_sft", grounding_weight=0)
    with pytest.raises(TypeError):
        smoke_recipe("robomme_pi05", stage="action_sft", lora=True)


def test_contract_rejects_a_policy_the_repository_does_not_vendor(tmp_path):
    contract = json.loads(CONTRACT_PATH.read_text())
    contract["configurations"]["robomme_pi05"]["source"] = "cogact_base"
    path = tmp_path / "author_recipes.json"
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError):
        load_contract(path)
