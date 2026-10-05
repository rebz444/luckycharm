"""Figure 1 — run all tasks in dependency order.

Figure 1 makes three points: (1) task mechanics + reward function (Task 1),
(2) mice learn the novel task (Task 2 learning curves), and (3) Short vs Long
groups wait significantly different amounts under the same reward function
(group_difference).

"Trained behavior" (Task 1 empirical waits, group_difference) is the last 1/3 of
each mouse's sessions (C.late_sessions) — there is no separate expert/novice
criterion.

Run:  python analysis/fig1/run_all.py
"""

import task1_task_characterization as t1
import task2_learning_curves as t2
import task2_stats as t2s
import group_difference as gd


def main():
    print("=" * 70, "\nFIGURE 1 — Task 2: learning curves + metric table\n", "=" * 70)
    t2.main()
    print("=" * 70, "\nFIGURE 1 — Task 2: statistics (LMMs)\n", "=" * 70)
    t2s.main()
    print("=" * 70, "\nFIGURE 1 — Task 1: task characterization\n", "=" * 70)
    t1.main()
    print("=" * 70, "\nFIGURE 1 — Group difference in wait time\n", "=" * 70)
    gd.main()
    print("\nFigure 1 complete. See figures/fig1/ and results/.")


if __name__ == '__main__':
    main()
