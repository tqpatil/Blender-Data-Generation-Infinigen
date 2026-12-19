from lbmca.synth.house_tour_batch import item_identity, make_batch
from lbmca.synth.house_tour_workflow import evaluate_item


def _scene():
    batch = make_batch(name="test", count=1, start_seed=99, with_mixamos=False,
                       frames=104, shards=4, camera_speed_scale=.85)
    return batch["scene_config"], item_identity(batch, 0)


def test_slow_camera_drives_all_follow_on_stages():
    config, item = _scene()
    results = {}
    seen = []
    while True:
        jobs, terminal = evaluate_item(config, item, results, {})
        if terminal:
            assert terminal["status"] == "succeeded"
            break
        assert jobs
        seen.extend(jobs)
        results.update({job.key: {"ok": True} for job in jobs})
    build = seen[0]
    assert (build.stage, build.cpu, build.args["base_frames"], build.args["frames"]) == ("build", 4, 104, 122)
    rendered = [n for s in seen if s.stage == "render"
                for n in range(s.args["frame_start"], s.args["frame_end"] + 1)]
    masked = [n for s in seen if s.stage == "mask" for n in range(s.args["start"] + 1, s.args["stop"] + 1)]
    assert rendered == masked == list(range(1, 123))
    assert seen[-1].stage == "pack" and seen[-1].args["frames"] == 122


def test_failed_shard_waits_for_other_live_shards_before_retry():
    config, item = _scene()
    [build], _ = evaluate_item(config, item, {}, {})
    results = {build.key: {"ok": True}}
    renders, _ = evaluate_item(config, item, results, {})
    results[renders[0].key] = {"ok": False, "error": "preempted"}
    assert evaluate_item(config, item, results, {renders[1].key}) == ([], None)
    [retry], terminal = evaluate_item(config, item, results, {})
    assert terminal is None and retry.args["seed"] == item["seed_candidates"][1]
