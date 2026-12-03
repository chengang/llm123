
# my_plugin/src/my_plugin/__init__.py

def register(registry):
    registry["greet"] = _greet
    registry["goodbye"] = _goodbye

def _greet():  return "my_plugin: hello"
def _goodbye(): return "my_plugin: byebye"