"""The background music loop must be a real, loadable asset, and loading
it must never crash the game even with no real audio device (e.g. a
headless CI environment) -- the game has to stay fully playable either
way, with or without sound.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from game.run_game import BACKGROUND_MUSIC_PATHS, init_background_music, music_tier_for_speed


def test_background_music_assets_exist():
    assert set(BACKGROUND_MUSIC_PATHS) == {"calm", "medium", "fast"}
    for path in BACKGROUND_MUSIC_PATHS.values():
        assert path.is_file()
        assert path.stat().st_size > 0


def test_init_background_music_never_raises():
    # with SDL_AUDIODRIVER=dummy this should succeed (True); the function
    # itself is also written to swallow pygame.error and return False
    # rather than propagate, for real environments with no audio device
    assert init_background_music() in (True, False)


def test_music_tempo_tracks_playback_speed():
    # SPEED_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0] -> indices 0-4
    assert music_tier_for_speed(0) == "calm"  # 1x
    assert music_tier_for_speed(1) == "calm"  # 2x
    assert music_tier_for_speed(2) == "medium"  # 4x
    assert music_tier_for_speed(3) == "fast"  # 8x
    assert music_tier_for_speed(4) == "fast"  # 16x
