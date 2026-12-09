import hydra

from reself.training.trainers.geometry import GeometryTrainer


@hydra.main(version_base="1.2", config_path="configs", config_name="stage1")
def main(cfg):
    GeometryTrainer(cfg).train()


if __name__ == "__main__":
    main()
