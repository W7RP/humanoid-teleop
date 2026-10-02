# Test media

Short clips cut and downscaled from Wikimedia Commons by
`scripts/make_fixtures.py`, which pins each source by SHA-256 and can rebuild
them.

| File | Source | License |
|---|---|---|
| `signer_upper_body.mp4`, `signer_frames/` | ["Alphabets - Ghanaian Sign Language"](https://commons.wikimedia.org/wiki/File:Alphabets_-_Ghanaian_Sign_Language.webm), frames 930–1019, 480×270 | CC0 |
| `squat_full_body.mp4` | ["Squat - exercise demonstration video"](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) by FitnessScape, frames 0–104, 480×270 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `no_person.mp4` | ["Jumping jack slow motion"](https://commons.wikimedia.org/wiki/File:Jumping_jack_slow_motion.webm) by Earthperp, frames 0–29, 320×180 | CC0 |

The squat clip is trimmed and downscaled from the original. Despite its title,
the "jumping jack" clip shows an ant on concrete, which makes it a useful
no-person case.
