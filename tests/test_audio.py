"""The background music loop must be a real, loadable asset, and loading
it must never crash the game even with no real audio device (e.g. a
headless CI environment) -- the game has to stay fully playable either
way, with or without sound.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from game.run_game import BACKGROUND_MUSIC_PATH, init_background_music


def test_background_music_asset_exists():
    assert BACKGROUND_MUSIC_PATH.is_file()
    assert BACKGROUND_MUSIC_PATH.stat().st_size > 0


def test_init_background_music_never_raises():
    # with SDL_AUDIODRIVER=dummy this should succeed (True); the function
    # itself is also written to swallow pygame.error and return False
    # rather than propagate, for real environments with no audio device
    assert init_background_music() in (True, False)
