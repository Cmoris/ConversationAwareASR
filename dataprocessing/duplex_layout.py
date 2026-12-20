"""Pair extracted DuplexConv annotations with loose or tar-backed WAVs."""

from dataclasses import replace
from pathlib import PurePosixPath
import tarfile

from lhotse import AudioSource, Recording


def index_recordings(root, annotations):
    from lhotse.shar.lazy_pointer import encode_pointer
    import soundfile as sf

    by_domain = {}
    for path in annotations:
        domain = path.relative_to(root).parts[0]
        by_domain.setdefault(domain, set()).add(path.stem)

    recordings = {}
    for domain, stems in by_domain.items():
        audio_dir = root / domain / "audios"
        loose = {}
        archived = {}
        for wav in sorted(audio_dir.rglob("*")):
            if wav.is_file() and wav.suffix.lower() == ".wav" and wav.stem in stems:
                if wav.stem in loose:
                    raise ValueError(f"{domain}: multiple WAV files named {wav.name}")
                loose[wav.stem] = Recording.from_file(wav)

        for shard in sorted(audio_dir.rglob("*.tar")):
            with tarfile.open(shard, mode="r:") as tar:
                for member in tar:
                    name = PurePosixPath(member.name)
                    if (not member.isfile() or name.suffix.lower() != ".wav"
                            or name.stem not in stems or name.stem in loose):
                        continue
                    if name.stem in archived:
                        raise ValueError(f"{domain}: multiple TAR members named {name.name}")
                    with tar.extractfile(member) as wav:
                        info = sf.info(wav)
                    channels = list(range(info.channels))
                    end = member.offset_data + ((member.size + 511) // 512) * 512
                    source = encode_pointer(
                        shard, member.offset, end, expected_name=member.name, strict=True
                    )
                    archived[name.stem] = Recording(
                        id=name.stem, sources=[AudioSource("shar_ptr", channels, source)],
                        sampling_rate=info.samplerate, num_samples=info.frames,
                        duration=info.frames / info.samplerate,
                    )
        recordings[domain] = {**loose, **archived}

    matched = {}
    for path in annotations:
        relative = path.relative_to(root)
        recording = recordings[relative.parts[0]].get(path.stem)
        if recording is not None:
            matched[path] = replace(recording, id=relative.with_suffix("").as_posix())
    if not matched:
        raise ValueError(f"No DuplexConv JSON/WAV pairs found under {root}")
    return matched
