# GameTheoryRPS

Spatial agent-based simulation of a **Rock-Paper-Scissors variant of the Prisoner's Dilemma** on a 2D toroidal grid, extending the imitation-and-migration framework of Helbing & Yu (*PNAS*, 2009). See [`submission.pdf`](./submission.pdf) for the full game-theoretic analysis, payoff matrices, and plots.

## Simulation Mechanics

Agents occupy an $N \times N$ grid (default $50 \times 50$, density $0.5$) and update in random order each step:

1. **Play**: Compete against the 4 von Neumann neighbors and sum the payoffs.
2. **Imitate**: With probability $1 - r$, copy the highest-payoff neighbor's strategy; with probability $r$, mutate randomly (cooperative strategy with probability $q$, otherwise uniform over the remaining strategies).
3. **Move**: Migrate to the empty cell within a $(2m+1) \times (2m+1)$ neighborhood that maximizes expected payoff under the agent's current strategy.

Implemented payoff variants (`games.py`):
- `PrisonersDilemma` — standard baseline replicating Helbing & Yu (2009).
- `ModifiedRockPaperScissors` / `CollaborativeModifiedRPS` / `StableRPS` — 3-strategy RPS games with Rock as a cooperative tie ($T=1.3, R=1.0, P=0.1, S=0.0$).

## Key Findings

- **Baseline replication**: Success-driven migration and imitation produce self-organized clusters of cooperators resilient to defectors and imitation noise.
- **Modified RPS dynamics**: Scissors agents rapidly die out (appearing only briefly due to imitation noise), converging to stable cooperative Rock clusters bordered by Paper agents.

## Usage

Requires `numpy`, `matplotlib`, and `tqdm`:

```bash
python simulation.py
```

Edit `simulation.py` to switch between game variants (`PrisonersDilemma`, `ModifiedRockPaperScissors`, `CollaborativeModifiedRPS`, `StableRPS`) or grid parameters (`m`, `r`, `q`, `p_agents`). Grid snapshots and payoff curves are saved to `plots/<exp_name>/`.

## Files

| File | Description |
| :--- | :--- |
| `games.py` | Payoff matrices and rules for Prisoner's Dilemma and modified RPS variants |
| `grid.py` | `Agent`, `Grid` simulation loop, and `GridVisualizer` plotting utilities |
| `simulation.py` | Entrypoint to run experiments and export grid/payoff figures |
| `submission.pdf` | Full write-up (Nash equilibrium analysis, setup, and results) |
