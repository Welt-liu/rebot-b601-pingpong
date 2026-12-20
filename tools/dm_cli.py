"""Chinese terminal labels for the DM camera and bounce entry points."""
import argparse
import sys


class ZhArgumentParser(argparse.ArgumentParser):
    """Localize the operator interface without changing global argparse behavior."""

    def __init__(self, **kwargs):
        super().__init__(add_help=False, **kwargs)
        self._positionals.title = "位置参数"
        self._optionals.title = "选项"
        self.add_argument("-h", "--help", action="help", help="显示帮助并退出")

    def format_usage(self):
        return super().format_usage().replace("usage: ", "用法  ", 1)

    def format_help(self):
        return super().format_help().replace("usage: ", "用法  ", 1)

    def error(self, message):
        for source, text in (
            ("the following arguments are required: ", "缺少必填参数 "),
            ("unrecognized arguments: ", "无法识别的参数 "),
            ("not allowed with argument ", "不能与以下参数同时使用 "),
            ("expected 2 arguments", "需要两个值"),
            ("expected 3 arguments", "需要三个值"),
            ("argument ", "参数 "),
            ("expected one argument", "需要一个值"),
            ("invalid choice: ", "选项值无效 "),
            ("choose from ", "可选值为 "),
            ("invalid int value: ", "请输入整数，收到 "),
            ("invalid float value: ", "请输入数值，收到 "),
        ):
            message = message.replace(source, text)
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog} 参数错误，{message}\n")
