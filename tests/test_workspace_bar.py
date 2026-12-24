from waerhouse.ui.workspace_bar import WorkspaceBar


def test_buttons_keep_their_width_beside_a_long_path(qtbot):
    bar = WorkspaceBar()
    qtbot.addWidget(bar)
    bar.set_path("workspaces/rooms/d5c146122d0c")
    bar.resize(720, 40)
    bar.show()
    qtbot.waitExposed(bar)
    for button in (bar.browse, bar.reset, bar.sandbox):
        assert button.width() >= button.sizeHint().width()
        assert button.isVisible()
