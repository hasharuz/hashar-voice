# Hashar voice

Makes the Uzbek and English recordings of the study notes on https://hasharuz.github.io. Hashar is a student project, not an official university resource.

The notes were written and translated with the help of AI and have not been checked by teachers. The voices are synthetic.

- `voice/sayuz.zip`, `voice/sayen.zip`: the notes as text for reading aloud
- `voice/runuz.json`, `voice/runen.json`: which notes to voice; a change to it starts the job
- `voice/ttsuz.py`: the Uzbek job itself, `voice/listenuz.py`: a speech recogniser checks a piece of each recording
- `voice/readen.py`, `voice/ttsen.py`, `voice/listenen.py`: the same for English

Tools: Ovoz TTS by ali10x (Apache 2.0), Kokoro by hexgrad (Apache 2.0), Chatterbox by Resemble AI (MIT), chatterbox-finetuning by gokhaneraslan (Apache 2.0), GigaEdge TTS by ai-sage (MIT), audio.cpp.
