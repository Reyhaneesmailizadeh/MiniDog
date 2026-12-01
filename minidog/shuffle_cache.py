"""Rewrite a cache of precomputed shards with its samples in one random order.

The precompute scripts write shards in the order of the source photos, which is sorted by
breed, so each 500-sample shard holds only 2-3 breeds. Training reads a shard front to back,
and the shuffle buffer is what mixes the breeds within a batch: the paper's runs use
dataset.shuffle_buffer: 5000 (about ten shards), which costs about 3.3 GB of RAM per loader
worker. After this one-time pass every shard is a random draw from the whole set, so a
500-sample buffer already mixes all breeds into each batch.

Samples are copied byte for byte; only their order and the shard file names change. The
manifest and null_text.pt are copied along. The output needs as much disk as the input; once
it is written, the input can be deleted.

Usage:
    uv run python -m minidog.shuffle_cache \\
        --input-dir data/dog-t2i-diffusion-data/dogs_recaptioned_latents_e2e-invae_eupe \\
        --output-dir data/dog-t2i-diffusion-data/dogs_recaptioned_latents_e2e-invae_eupe_shuffled
"""

import argparse
import io
import json
import random
import shutil
import tarfile
from collections import Counter
from pathlib import Path

from tqdm import tqdm


def sample_key(name: str) -> str:
    """WebDataset's grouping key: the path up to the first dot of the file name."""
    folder, _, base = name.rpartition("/")
    stem = base.split(".", 1)[0]
    return f"{folder}/{stem}" if folder else stem


def index_shards(shards):
    """Map each sample key to its files as (shard index, name, data offset, size), in shard order."""
    samples = {}
    for i, path in enumerate(tqdm(shards, desc="Indexing")):
        with tarfile.open(path) as tar:
            for member in tar:
                if member.isfile():
                    samples.setdefault(sample_key(member.name), []).append(
                        (i, member.name, member.offset_data, member.size))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-shard", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    shards = sorted(input_dir.glob("*.tar"))
    if not shards:
        raise ValueError(f"no .tar shards in {input_dir}")
    if output_dir.resolve() == input_dir.resolve():
        raise ValueError("--output-dir must differ from --input-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("*.tar")):
        raise ValueError(f"{output_dir} already holds shards; remove them first")

    samples = index_shards(shards)
    keys = sorted(samples)
    random.Random(args.seed).shuffle(keys)
    print(f"{len(keys)} samples in {len(shards)} shards -> "
          f"{-(-len(keys) // args.samples_per_shard)} shuffled shards of {args.samples_per_shard}")

    sources = [open(p, "rb") for p in shards]
    breeds_per_shard = []
    try:
        for start in tqdm(range(0, len(keys), args.samples_per_shard), desc="Writing"):
            chunk = keys[start:start + args.samples_per_shard]
            out_path = output_dir / f"shard-{start // args.samples_per_shard:05d}.tar"
            with tarfile.open(out_path, "w") as out:
                for key in chunk:
                    for shard_idx, name, offset, size in samples[key]:
                        src = sources[shard_idx]
                        src.seek(offset)
                        info = tarfile.TarInfo(name)
                        info.size = size
                        out.addfile(info, io.BytesIO(src.read(size)))
            breeds_per_shard.append(len(Counter(k.split("/", 1)[0] for k in chunk)))
    finally:
        for f in sources:
            f.close()

    for extra in ("_manifest.json", "null_text.pt"):
        if (input_dir / extra).exists():
            shutil.copy2(input_dir / extra, output_dir / extra)
    manifest_path = output_dir / "_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest.update(shuffled_from=str(input_dir), shuffle_seed=args.seed)
        manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Wrote {len(breeds_per_shard)} shards to {output_dir}; breeds per shard: "
          f"min {min(breeds_per_shard)}, max {max(breeds_per_shard)} "
          f"(of {len(Counter(k.split('/', 1)[0] for k in keys))} in the set)")


if __name__ == "__main__":
    main()
