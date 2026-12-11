#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import socket


def main():
    host = "127.0.0.1"
    port = 9090

    try:
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(3.0)
        client.connect((host, port))

        client.sendall(b"manual_ok")

        resp = client.recv(1024).decode("utf-8", errors="ignore")
        print(f"[manual_send_ok] 主程序返回：{resp.strip()}")

    except ConnectionRefusedError:
        print("[manual_send_ok] 连接失败：主程序的手动控制端口没有启动")
    except socket.timeout:
        print("[manual_send_ok] 连接超时")
    except Exception as e:
        print(f"[manual_send_ok] 发送失败：{e}")
    finally:
        try:
            client.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()