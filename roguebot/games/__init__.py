"""Games the bot can play. A game is a *profile* (JSON in games/profiles/, user-editable) plus an *adapter*:

    terminal    rogue, nethack, brogue (--term), adom ...      pseudo-terminal + VT100 screen       (terminal.py)
    graphical   cogmind, caves of qud, rogue elements ...      screenshots + learned glyph grid     (graphical.py)
    monsterlily Monster Lily                                   the dedicated pixel-exact reader     (monsterlily.py)

Every adapter is wrapped into the same gymnasium env (env.py) so the three-tier agent, the supervisor (endless
play cycle) and the trainer do not care which game runs.
"""
