# Review checklist for delegated code

Work down the list before you accept anything an agent has written. The agent's own summary of what
it did is not evidence. Replace `<...>` with your own file names.

## What changed

- [ ] `git status` lists only the files the specification allowed.
- [ ] `git diff` shows no change to any file that was there before. (It does not show new files:
      Git lists those as "untracked", and you read them in the editor.)
- [ ] `git diff main -- <test file>` prints nothing: the tests are the ones you committed.
- [ ] No library was added: read the `import` lines, and check that `requirements.txt` is unchanged.

## Does it work

- [ ] You ran the tests yourself, and all of them passed.
- [ ] You tried it on a case whose answer you know and the agent was not given.
- [ ] The code does the task. It does not contain the tests' answers, or a special case for them.

## For a trading rule

- [ ] No look-ahead: each decision uses only prices known when the trade is made.
- [ ] The accounts balance: every share bought is sold, and none is sold that was not held.
- [ ] A result that looks too good has been explained, not celebrated.

## Can you answer for it

- [ ] You have read every line and can explain it.
- [ ] You have written down which tool you used, for what, and how you checked the result.
