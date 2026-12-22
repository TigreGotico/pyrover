# pyrover

Combine several outputs for the same input into one better output: align them into slots, then vote slot by slot.

pyrover implements ROVER (Fiscus 1997) and the methods that came from it in speech recognition, OCR, machine translation, tagging, crowd transcription and diarization. A token can be any hashable value, so one engine serves all of these fields. The package has no dependencies.

The name "pyrover" is provisional.

```python
from pyrover import ROVER

ROVER()(["the cat sat", "the cat sad", "a cat sat"])
# 'the cat sat'
```

From files, with no Python code:

```bash
pyrover combine a.txt b.txt c.txt
pyrover score ref.txt hyp.txt
```

See [docs/cli.md](https://github.com/TigreGotico/pyrover/blob/dev/docs/cli.md) for all commands.

The documentation starts at [docs/index.md](https://github.com/TigreGotico/pyrover/blob/dev/docs/index.md).

## Licence

Apache-2.0.
