# Conventions for this repository

- Returns are simple returns, written as decimals: 0.01 is 1%. An equity curve is `(1 + returns).cumprod()`.
- A signal uses closes up to and including its own day. A position is the signal moved forward by one trading day: `position = signal.shift(1).fillna(0.0)`. A strategy's return is `position * asset_return`.
- No look-ahead: nothing on day t may use a price that was not known when the trade was made.
- Random numbers come from `np.random.default_rng(seed)`, with the seed written in the code.
- Do not add a new library. Use what is already in `requirements.txt`.
- Never change the files under `data/` or `tests/`. Do not change any test to make it pass.
- Tests are run with `python3 -m pytest` from the repository's top folder.
- Write comments, docstrings and text in Australian spelling.
