import argparse

from app.evaluation.build_dataset import build_dataset

p = argparse.ArgumentParser()
p.add_argument("--per-doc", type=int, default=4, help="questions par chapitre")
build_dataset(per_doc=p.parse_args().per_doc)