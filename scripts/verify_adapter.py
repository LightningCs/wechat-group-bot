"""手工验证接入层：需要微信已登录。运行：uv run python scripts/verify_adapter.py <测试群ID>"""
import sys

from wechat_group_bot.adapter.wechatauto_replica import WechatautoReplicaAdapter


def main(group_id: str) -> None:
    adapter = WechatautoReplicaAdapter()
    print("数据库检查：", adapter.check())
    print("前 5 个群：")
    for group in adapter.list_groups()[:5]:
        print(f"  {group.group_id}  {group.name}")
    print("最近 3 条消息：")
    for message in adapter.recent_messages(group_id, 3):
        print(f"  seq={message.sort_seq} sender={message.sender_id}({message.sender_name})"
              f" self={message.is_self} system={message.is_system} text={message.text!r}")
    print("发送测试消息：", adapter.send_text(group_id, "智能体接入测试，请忽略"))


if __name__ == "__main__":
    main(sys.argv[1])
