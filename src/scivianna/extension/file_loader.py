"""Extension that lets the user pick and load files into the slave."""

import functools
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict

import panel as pn

from scivianna import theme
from scivianna.component.server_file_browser import ServerFileBrowser
from scivianna.component.tool_widgets import action_button, caption, settings_column, text_html
from scivianna.constants import GEOMETRY
from scivianna.extension.extension import Extension
from scivianna.icon import get_icon
from scivianna.logging_config import get_logger
from scivianna.plotter_2d.generic_plotter import Plotter2D

if TYPE_CHECKING:
    from scivianna.panel.visualisation_panel import VisualizationPanel
    from scivianna.slave import ComputeSlave


logger = get_logger(__name__)


class FileLoader(Extension):
    """Extension to load files and send them to the slave."""

    short_title = "Files"

    def __init__(self, slave: "ComputeSlave", plotter: Plotter2D, panel: "VisualizationPanel"):
        """Constructor of the extension, saves the slave and the panel

        Parameters
        ----------
        slave : ComputeSlave
            Slave computing the displayed data
        plotter : Plotter2D
            Figure plotter
        panel : VisualizationPanel
            Panel to which the extension is attached
        """
        super().__init__(
            "Load new files",
            get_icon("file_open"),
            slave,
            plotter,
            panel,
        )

        self.description = """
The file loader extension lets you browse files on the server file system to provide it to the code interface.
"""
        """
            Widget To send the input file
        """

        self.file_browsers: Dict[str, ServerFileBrowser] = {}

        def load_file(event, browser_name: str):
            """Request the slave to load an input file. If the file is a geometry file, the slave is reseted

            Parameters
            ----------
            data : Any
                File input data property.
            """
            file_path = self.file_browsers[browser_name].selected_file

            if file_path is not None:
                if browser_name == GEOMETRY:
                    self.slave.reset()

                self.slave.read_file(file_path, browser_name)

                self._tell_file_loaded(file_path, browser_name)

        file_input_list = self.slave.get_file_input_list()

        folder_path = None
        loaded_files = self.slave.file_read
        for path, _ in loaded_files:
            if os.path.isfile(str(path)):
                folder_path = Path(path).parent

        for name, _ in file_input_list:
            self.file_browsers[name] = ServerFileBrowser(
                folder_path=folder_path, name=str(name), width=280
            )
            self.file_browsers[name].param.watch(
                functools.partial(load_file, browser_name=name), "selected_file"
            )

        self.loaded_names: Dict[str, pn.pane.HTML] = {
            name: pn.pane.HTML("", margin=theme.margins(2, 2), sizing_mode="stretch_width")
            for name in self.file_browsers
        }
        """Text displaying the loaded file, for each file type"""
        self.update_loaded_names()

        self.file_loader_list = []
        for name, browser in self.file_browsers.items():
            browser.select.param.update(
                label="Browse the server",
                width=None,
                sizing_mode="stretch_width",
                margin=theme.margins(8, 4),
            )
            self.file_loader_list += [caption(str(name), 12), self.loaded_names[name], browser]

        self.reload_button = action_button("Reload files")
        self.reload_button.on_click(self.reload_files)
        self._update_reload_button()

    def _tell_file_loaded(self, file_path: str, file_key: str):
        """Updates the panel, and the other ones displaying the slave, after a file was read"""
        self.panel.trigger_on_file_load(file_path, file_key)
        self.panel.recompute()
        if self.panel.file_load_callback is not None:
            self.panel.file_load_callback(self.panel, file_path, file_key)

    def _last_files(self) -> Dict[str, str]:
        """Returns the last file of each type read by the slave, in the order they were read"""
        files = {}
        for path, label in self.slave.file_read:
            files.pop(label, None)
            files[label] = path
        return files

    def _update_reload_button(self):
        """The files can be read again if they are all on the disk, not given as python objects"""
        files = self._last_files().values()
        self.reload_button.visible = len(files) > 0 and all(
            isinstance(path, (str, Path)) and os.path.isfile(path) for path in files
        )

    def reload_files(self, *args):
        """Reads the files again, to display what changed on the disk"""
        files = self._last_files()
        missing = [str(path) for path in files.values() if not os.path.isfile(path)]
        if missing:
            logger.error("Files not found: %s", missing)
            if pn.state.notifications is not None:
                pn.state.notifications.error(f"File not found: {missing[0]}", duration=5000)
            return

        self.slave.reset()
        for label, path in files.items():
            self.slave.read_file(path, label)
        for label, path in files.items():
            self._tell_file_loaded(path, label)

    def update_loaded_names(self):
        """Displays the name of the last file of each type read by the slave"""
        for name, pane in self.loaded_names.items():
            files = [Path(str(path)).name for path, label in self.slave.file_read if label == name]
            content = text_html(
                files[-1] if files else "Nothing loaded",
                color="text" if files else "muted",
                size=13,
                weight=550 if files else 400,
            )
            pane.object = (
                f"<div style='padding:9px 12px;border-radius:{theme.RADIUS};"
                f"background:{theme.colors['field']}'>{content}</div>"
            )

    def on_file_load(self, file_path: str, file_key: str):
        """Displays the name of the new file

        Parameters
        ----------
        file_path : str
            Path of the loaded file
        file_key : str
            Key associated to the loaded file
        """
        self.update_loaded_names()
        self._update_reload_button()

    def make_gui(
        self,
    ) -> pn.viewable.Viewable:
        """Returns a panel viewable to display in the extension tab.

        Returns
        -------
        pn.viewable.Viewable
            Viewable to display in the extension tab
        """
        return settings_column(*self.file_loader_list, self.reload_button)

    def to_json(self) -> dict:
        """Returns a dictionary with the information required to rebuild the extension.

        Returns
        -------
        dict
            Information dictionary
        """
        loaded_files = {}
        for name, browser in self.file_browsers.items():
            if browser.selected_file:
                loaded_files[name] = browser.selected_file
        return {"loaded_files": loaded_files}

    @classmethod
    def from_json(cls, extension: "FileLoader", info_dict: dict) -> "FileLoader":
        """Restores the extension from its information dict.

        Parameters
        ----------
        extension : FileLoader
            Extension instance to restore
        info_dict : dict
            Dictionary containing extension state information

        Returns
        -------
        FileLoader
            Restored extension
        """
        extension._restoring = True

        # Note: Files are not reloaded here as they may not exist at restore time
        # The loaded_files info is stored for reference but files need to be loaded manually
        loaded_files = info_dict.get("loaded_files", {})
        for name, file_path in loaded_files.items():
            if name in extension.file_browsers:
                browser = extension.file_browsers[name]
                # Set the selected file path in the browser if it exists
                if os.path.exists(file_path):
                    browser.selected_file = file_path

        extension._restoring = False
        return extension
