import re


MOLECULE_RELAXED_ENERGY_CIF_24k_design= {
    "annotation_path": "/home/dataset-local/liyanjie/Qwen2.5-VL-main/data_many_turn/training_data_single_CIF_24k_cell_with_inverse_design_v2.json", 
    "data_path": "", 
}
MOLECULE_RELAXED_ENERGY_CIF_340k_design= {
    "annotation_path": "/home/dataset-local/liyanjie/Qwen2.5-VL-main/data_many_turn/training_data_single_CIF_340k_cell_with_inverse_design_v2.json", 
    "data_path": "", 
}

data_dict = {
    "MOLECULE_RELAXED_ENERGY_CIF_24k_design":MOLECULE_RELAXED_ENERGY_CIF_24k_design,
    "MOLECULE_RELAXED_ENERGY_CIF_340k_design":MOLECULE_RELAXED_ENERGY_CIF_340k_design,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["DEMO1%100"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
