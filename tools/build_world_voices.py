"""Build the World voice clips from https://www.openslr.org/resources/12/test-clean.tar.gz."""

import argparse
import io
import tarfile
from pathlib import Path

import soundfile as sf

from build_web_samples import RATE, TARGET, finish

# LibriSpeech test-clean, Panayotov et al. (2015), CC BY 4.0.
READERS = {
    "2094-142345-0053": "speaker-c",
    "6930-75918-0007": "speaker-d",
    "3575-170457-0034": "speaker-e",
    "1320-122617-0005": "speaker-f",
    "2961-961-0006": "speaker-g",
    "5639-40744-0010": "speaker-h",
}


def build(archive: Path) -> None:
    remaining = READERS.copy()
    with tarfile.open(archive, "r|gz") as corpus:
        for member in corpus:
            path = Path(member.name)
            if not member.isfile() or path.suffix != ".flac" or path.stem not in remaining:
                continue
            audio, rate = sf.read(io.BytesIO(corpus.extractfile(member).read()), dtype="float32")
            if rate != RATE or audio.ndim != 1:
                raise ValueError(f"Unexpected format for {path}")
            name = remaining.pop(path.stem)
            sf.write(TARGET / f"{name}.wav", finish(audio), RATE, subtype="PCM_16")
            if not remaining:
                return
    raise ValueError(f"Missing utterances: {sorted(remaining)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
