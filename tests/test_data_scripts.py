import subprocess
import sys

import yaml

import numpy as np

from autorole.data.uci_hydraulic import load_uci_hydraulic_dataset


def _run_script(args):
    return subprocess.run(args, text=True, capture_output=True, check=False)


def test_retired_uwa_preserves_rights_without_an_active_download_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    source = datasets["uwa_underground_farm"]
    assert source["access"] == "manual" and source["files"] == []
    assert "CC BY" in source["rights_note"]
    assert "10.26182/5d8036e5c4ca7" in source["rights_note"]
    assert "boundary" not in source
    assert "Retired" in source["manual_instruction"]
    assert "EXPERIMENT_INDEX.jsonl" in source["manual_instruction"]


def test_prepare_intel_lab_missing_data_is_clean(tmp_path):
    result = _run_script([
        sys.executable,
        "scripts/data/prepare_intel_lab.py",
        "--raw-dir",
        str(tmp_path / "missing_intel"),
    ])

    assert result.returncode == 2
    assert "No Intel Lab data file found" in result.stderr
    assert "Traceback" not in result.stderr


def test_prepare_lwsndr_missing_data_is_clean():
    result = _run_script([sys.executable, "scripts/data/prepare_lwsndr.py"])

    assert result.returncode == 2
    assert "No converted LWSNDR CSV found" in result.stderr
    assert "Traceback" not in result.stderr


def test_dataset_source_manifest_pins_automatic_downloads():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]

    automatic = (
        "intel",
        "lwsndr",
        "flocklab_link_quality",
        "beijing_air_quality",
        "freiburg_weather",
        "lora_gps_gateway",
        "uci_hydraulic",
        "indoor_fire",
        "industrial_fire",
        "kaist_vibration",
        "metropt3",
        "opportunity",
        "pamap2",
        "mhealth",
        "dsads",
        "daphnet_fog",
        "fog_star",
        "wesad",
        "battledim",
        "batadal",
        "exathlon",
    )
    for name in automatic:
        assert datasets[name]["access"] == "automatic"
        for source in datasets[name]["files"]:
            assert source["url"].startswith("https://")
            assert len(source["sha256"]) == 64


def test_battledim_source_pins_development_and_held_evaluation_years():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["battledim"]
    names = {source["name"] for source in dataset["files"]}

    assert dataset["source_page"] == "https://zenodo.org/records/4017659"
    assert names == {
        "pressure_2018",
        "demands_2018",
        "flows_2018",
        "levels_2018",
        "leakage_2018",
        "pressure_2019",
        "leakage_2019",
        "nominal_network",
        "source_readme",
        "fixed_leak_report_2018",
    }
    by_name = {source["name"]: source for source in dataset["files"]}
    assert by_name["pressure_2019"]["sha256"] == (
        "a4af6616059cc9b366bbab76d880b2c772df544970c6ff4d4a29a58704ce05b1"
    )
    assert by_name["leakage_2019"]["sha256"] == (
        "b2ffe56b6c2f3b6cdb6aae9aeb30b9c425ba911fff8e3716ae543a56ff7576cd"
    )
    assert "reserved for evaluation" in dataset["rights_note"]


def test_batadal_source_separates_development_from_sealed_test_archive():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    development = datasets["batadal"]
    sealed = datasets["batadal_test_sealed"]
    by_name = {source["name"]: source for source in development["files"]}

    assert set(by_name) == {
        "nominal_network",
        "attackfree_training",
        "partially_labeled_development",
        "official_development_attack_intervals",
    }
    assert by_name["official_development_attack_intervals"]["sha256"] == (
        "18d21b6404e0384a8e7cb32389282e92c5cf67d9d7509491332a7dc3c4b7e1f3"
    )
    assert "ATT_FLAG is partial" in development["rights_note"]
    assert [source["name"] for source in sealed["files"]] == ["test_archive"]
    assert "do not extract" in sealed["rights_note"]


def test_exathlon_source_pins_process_failure_and_cpu_contention_rosters():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["exathlon"]
    files = dataset["files"]
    by_name = {row["name"]: row for row in files}
    process_names = [f"app{i}_process_failure_{trace}" for i, trace in zip(range(1, 7), (86, 88, 89, 90, 92, 93), strict=True)]
    traces = [by_name[name] for name in process_names]

    assert dataset["source_page"] == "https://github.com/exathlonbenchmark/exathlon"
    assert "CC BY-NC-SA 4.0" in dataset["rights_note"]
    assert [row["name"] for row in traces] == process_names
    assert [row["bytes"] for row in traces] == [
        7_234_633,
        7_280_678,
        11_709_464,
        7_056_009,
        6_733_477,
        6_843_492,
    ]
    assert by_name["app3_cpu_contention_81"]["sha256"] == (
        "274a8b558008e75478297402d566c0de61d63d3614f35554a1a2f97cbd00f4b2"
    )
    assert by_name["app3_cpu_contention_81"]["bytes"] == 8_793_054
    assert by_name["app5_cpu_contention_82"]["sha256"] == (
        "50ddac8e21a4d4410f6466b631350ec355f6be04fc66cbefb877e1c166f97d0c"
    )
    assert by_name["app5_cpu_contention_82"]["bytes"] == 7_918_090
    held_names = [
        "app8_cpu_contention_77",
        "app9_cpu_contention_78",
        "app10_cpu_contention_79",
        "app1_cpu_contention_80",
    ]
    assert [(by_name[name]["bytes"], by_name[name]["sha256"]) for name in held_names] == [
        (81_666_949, "72cdee8c028f36ca3b0bbf5b131956fb612d0b7508f4ec89905683898645e7d8"),
        (81_431_063, "ad74b59277fe98da8b663578eb6bfda8de9455eb0660970b10c0c834c5bf863f"),
        (72_882_315, "0f99cc76e0771a89b32d1d79ef1f6e5f87e6aae66622e62e5e4c4221d2db02d6"),
        (76_025_551, "caedf179c5a031099daa803bfc2cc84596c7de2c6bd4937d15c4154436cecae0"),
    ]
    assert by_name["ground_truth"]["sha256"] == (
        "07c743182da7a0ade145f2e7345cb99404349d47648a0188226ae7291f0602ce"
    )
    assert all(
        row["url"].startswith(
            "https://raw.githubusercontent.com/exathlonbenchmark/exathlon/"
            "4101f6087f902fa150e392b65c957976faa84e40/"
        )
        for row in files
    )
    assert "frozen for a value-held transfer evaluation" in dataset["rights_note"]


def test_beijing_air_source_pins_official_uci_archive_and_design_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["beijing_air_quality"]
    source = dataset["files"][0]

    assert dataset["source_page"].endswith("/dataset/501/beijingmultisiteairqualitydata")
    assert source["url"] == (
        "https://archive.ics.uci.edu/static/public/501/"
        "beijing+multi+site+air+quality+data.zip"
    )
    assert source["sha256"] == (
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
    )
    assert source["bytes"] == 8192212
    assert source["destination"] == "_downloads/beijing+multi+site+air+quality+data.zip"
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "March 2015 through February 2016 interval is already consumed" in dataset["rights_note"]
    assert "March 2016 through February 2017 remains reserved" in dataset["rights_note"]


def test_pamap2_source_pins_reviewed_outer_archive_and_catalog_layout():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    source = datasets["pamap2"]["files"][0]

    assert source["url"] == (
        "https://archive.ics.uci.edu/static/public/231/"
        "pamap2+physical+activity+monitoring.zip"
    )
    assert source["sha256"] == (
        "76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352"
    )
    assert source["bytes"] == 688226940
    assert source["destination"] == "_downloads/pamap2+physical+activity+monitoring.zip"
    assert source["extract"] == {"kind": "zip", "destination": "_downloads"}


def test_mhealth_source_pins_official_archive_and_closed_subject_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["mhealth"]
    source = dataset["files"][0]

    assert dataset["source_page"].endswith("/dataset/319/mhealth+dataset")
    assert source["url"] == (
        "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
    )
    assert source["sha256"] == (
        "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
    )
    assert source["bytes"] == 75567983
    assert source["destination"] == "_downloads/mhealth+dataset.zip"
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "subjects 7-10 remain outcome-closed" in dataset["rights_note"]


def test_dsads_source_pins_archive_and_distinguishes_sensor_units_from_radios():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["dsads"]
    source = dataset["files"][0]

    assert dataset["source_page"].endswith("/dataset/256/daily+and+sports+activities")
    assert source["url"] == (
        "https://archive.ics.uci.edu/static/public/256/"
        "daily+and+sports+activities.zip"
    )
    assert source["sha256"] == (
        "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"
    )
    assert source["bytes"] == 170_800_010
    assert source["destination"] == "_downloads/daily+and+sports+activities.zip"
    assert "CC BY 4.0" in dataset["rights_note"]
    note = dataset["rights_note"]
    assert "Five Xsens MTx units" in note and "wired to Xbus Master" in note
    assert "two ±5 g" in note and "three ±18 g" in note
    assert "not five identical independent radio nodes" in note
    assert "CRC touched all archive members" in note
    assert "subjects 6–8 remain reserved" in note


def test_daphnet_source_pins_official_archive_and_closed_subject_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["daphnet_fog"]
    source = dataset["files"][0]

    assert dataset["source_page"].endswith("/dataset/245/daphnet+freezing+of+gait")
    assert source["url"] == (
        "https://archive.ics.uci.edu/static/public/245/"
        "daphnet+freezing+of+gait.zip"
    )
    assert source["sha256"] == (
        "27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399"
    )
    assert source["bytes"] == 21_443_961
    assert source["destination"] == "_downloads/daphnet+freezing+of+gait.zip"
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "subjects 7-10" in dataset["rights_note"]
    assert "not globally fresh" in dataset["rights_note"]


def test_fog_star_source_pins_official_files_and_outcome_blind_split():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["fog_star"]
    sources = {source["name"]: source for source in dataset["files"]}

    sensor = sources["sensor_data"]
    assert dataset["source_page"] == "https://zenodo.org/records/17838806"
    assert sensor["sha256"] == (
        "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477"
    )
    assert sensor["bytes"] == 119_629_580
    assert sensor["destination"] == "_downloads/sensor_data.csv"
    split = dataset["scientific_split"]
    assert split["fit_subjects"] == [3, 8, 17, 9, 12, 22, 19, 1, 4, 6, 18]
    assert split["tune_subjects"] == [7, 16, 10, 13, 14]
    assert split["test_subjects"] == [21, 15, 20, 5, 11, 2]
    assert split["commitment_sha256"] == (
        "bf4984337959e6e1710d136cbf4d5d53bb8a22a2667b2d70da81610529e8fd2f"
    )
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "test labels must not be read" in dataset["rights_note"]


def test_freiburg_source_pins_official_records_and_fresh_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["freiburg_weather"]
    sources = {source["name"]: source for source in dataset["files"]}

    data = sources["hourly_temperature_humidity"]
    assert data["url"].startswith("https://zenodo.org/api/records/12732565/files/")
    assert data["sha256"] == (
        "75041f47a24327a6742fbbfa4d117d8b17fad6447d63cb997f18c7380da60c78"
    )
    assert data["bytes"] == 38521975
    metadata = sources["station_metadata"]
    assert metadata["url"].startswith("https://zenodo.org/api/records/12732552/files/")
    assert metadata["sha256"] == (
        "57c29aab2ab66ef91cd426f631a58e2ec80d8a49150822d53835e2fb019883f2"
    )
    assert metadata["bytes"] == 9135
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "May-August" in dataset["rights_note"]


def test_lora_gateway_source_pins_official_record_and_consumed_boundary():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["lora_gps_gateway"]
    source = dataset["files"][0]

    assert source["url"] == (
        "https://zenodo.org/api/records/13835721/files/dataset.csv/content"
    )
    assert source["sha256"] == (
        "a0570a19657b337f6dca0c6ad774e77236462756a8ab6def106186bb0dd8912f"
    )
    assert source["bytes"] == 104611
    assert source["destination"] == "_downloads/dataset.csv"
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "no row remains fresh" in dataset["rights_note"]


def test_aerpaw_source_pins_manual_dryad_archive_and_extracted_members():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["aerpaw_lorawan"]
    sources = {source["name"]: source for source in dataset["files"]}
    archive = sources["official_archive"]

    assert dataset["access"] == "manual"
    assert dataset["source_page"].endswith("10.5061/dryad.w0vt4b939")
    assert archive["url"].endswith("/3840956")
    assert archive["sha256"] == (
        "399fc4963194538e64fbe968f2acbcc53152b6e477be9a9eecc79b654db785bb"
    )
    assert archive["bytes"] == 1325002
    assert "proof-of-work" in dataset["manual_instruction"]
    assert "CC0 1.0" in dataset["rights_note"]
    assert "not a peer-mesh" in dataset["rights_note"]
    assert set(sources) == {
        "official_archive", "sigmf_metadata_member", "sigmf_data_member",
        "failed_packets_member", "gateway_count_table_member",
    }
    for name, source in sources.items():
        assert len(source["sha256"]) == 64, name
        assert source["bytes"] > 0, name


def test_wesad_source_pins_reviewed_archive_and_authorized_scope():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["wesad"]
    source = dataset["files"][0]

    assert source["url"] == "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
    assert source["sha256"] == (
        "5e15d2606adf16d819ba535c1786d92e94bae5ff5392f7ae01fb63f9938fd71c"
    )
    assert source["bytes"] == 2249444501
    assert source["destination"] == "_downloads/WESAD.zip"
    assert source["extract"] == {"kind": "zip", "destination": "."}
    assert "Research/non-commercial" in dataset["rights_note"]
    assert "2026-08-25" in dataset["rights_note"]
    assert "10.1145/3242969.3242985" in dataset["rights_note"]


def test_flocklab_source_pins_reviewed_july_through_october_archives():
    datasets = yaml.safe_load(open("configs/datasets/sources.yaml", encoding="utf-8"))["datasets"]
    dataset = datasets["flocklab_link_quality"]
    sources = {source["name"]: source for source in dataset["files"]}
    source = sources["july_2019_preprocessed"]

    assert source["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-07_preprocessed_all.zip/content"
    )
    assert source["sha256"] == (
        "bb1f4d2f7a58c70b2a83c43d10ff24e100bcead0fd1684c650dffc83573b7298"
    )
    assert source["bytes"] == 13660728
    assert source["destination"] == "_downloads/2019-07_preprocessed_all.zip"
    august = sources["august_2019_preprocessed"]
    assert august["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-08_preprocessed_all.zip/content"
    )
    assert august["sha256"] == (
        "4b718212b4c8bb4116292dd196ab10ac06e05b9f85667e80afd725fd2aed6b25"
    )
    assert august["bytes"] == 16617554
    assert august["destination"] == "_downloads/2019-08_preprocessed_all.zip"
    september = sources["september_2019_preprocessed"]
    assert september["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-09_preprocessed_all.zip/content"
    )
    assert september["sha256"] == (
        "d2fdb72bf515b1e3aa3b74c63e6fff403506ee80b08a5267aa2a8e7e30c58bee"
    )
    assert september["bytes"] == 19486095
    assert september["destination"] == "_downloads/2019-09_preprocessed_all.zip"
    october = sources["october_2019_preprocessed"]
    assert october["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-10_preprocessed_all.zip/content"
    )
    assert october["sha256"] == (
        "33ab7b3ade093e5203ede956f695ff1cb2314876f3f5bff4ca7a93d1ad40208b"
    )
    assert october["bytes"] == 4332269
    assert october["destination"] == "_downloads/2019-10_preprocessed_all.zip"
    november = sources["november_2019_preprocessed"]
    assert november["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-11_preprocessed_all.zip/content"
    )
    assert november["sha256"] == (
        "6f6c2a75e1f20c61adc8e3b704b655079fa1d6cf3ae5ed0bb55e7e065300ec71"
    )
    assert november["bytes"] == 2819619
    assert november["destination"] == "_downloads/2019-11_preprocessed_all.zip"
    december = sources["december_2019_preprocessed"]
    assert december["url"] == (
        "https://zenodo.org/api/records/3731498/files/"
        "2019-12_preprocessed_all.zip/content"
    )
    assert december["sha256"] == (
        "ac2eea03abcb8ccfc68827c62856d4d5fed3eef83dcd392d72c12c9918e1fb82"
    )
    assert december["bytes"] == 2820597
    assert december["destination"] == "_downloads/2019-12_preprocessed_all.zip"
    assert set(sources) == {
        "july_2019_preprocessed", "august_2019_preprocessed",
        "september_2019_preprocessed", "october_2019_preprocessed",
        "november_2019_preprocessed", "december_2019_preprocessed",
    }
    assert "CC BY 4.0" in dataset["rights_note"]
    assert "December" in dataset["rights_note"] and "January" in dataset["rights_note"]


def test_dataset_downloader_has_write_free_dry_run(tmp_path):
    result = _run_script(
        [
            sys.executable,
            "scripts/data/download_datasets.py",
            "--dataset",
            "intel",
            "--root",
            str(tmp_path / "raw"),
            "--dry-run",
        ]
    )

    assert result.returncode == 0
    assert '"status": "dry_run"' in result.stdout
    assert not (tmp_path / "raw").exists()


def test_uci_hydraulic_loader_uses_native_pressure_nodes_and_group_safe_splits(tmp_path):
    root = tmp_path / "uci_hydraulic" / "raw"
    root.mkdir(parents=True)
    profile = np.asarray(
        [
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
            [100, 100, 0, 130, 0],
            [100, 100, 1, 130, 0],
        ],
        dtype=np.int64,
    )
    np.savetxt(root / "profile.txt", profile, fmt="%d", delimiter="\t")
    for sensor_index in range(1, 7):
        values = np.arange(36, dtype=np.float32).reshape(6, 6) + sensor_index
        np.savetxt(root / f"PS{sensor_index}.txt", values, delimiter="\t")

    data = load_uci_hydraulic_dataset(tmp_path, steps_per_cycle=3)

    assert data.x.shape == (18, 6, 1)
    assert data.metadata["node_construction"] == "native_homogeneous_pressure_sensors"
    assert data.metadata["sequence_reset_indices"] == [0, 3, 6, 9, 12, 15]
    assert data.edge_index is None and data.coords is None
    split_groups = [set(data.metadata["split_groups"][name]) for name in ("train", "val", "test")]
    assert split_groups[0].isdisjoint(split_groups[1])
    assert split_groups[0].isdisjoint(split_groups[2])
    assert split_groups[1].isdisjoint(split_groups[2])
