import pytest

from wechat_group_bot.storage.db import Database


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "bot.db"))
    yield database
    database.close()
