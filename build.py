"""Inline data.json into template.html -> embedding-map.html"""
t = open("template.html", encoding="utf-8").read()
open("embedding-map.html", "w", encoding="utf-8").write(t.replace("/*DATA*/", open("data.json").read()))
