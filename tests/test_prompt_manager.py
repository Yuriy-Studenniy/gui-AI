import tempfile
import unittest
from pathlib import Path
from prompt_manager import compose_system_prompt, default_prompt_config, load_prompt_config, save_prompt_config

class PromptManagerTests(unittest.TestCase):
    def test_default_layer_order(self):
        config = default_prompt_config("BASE CHAT","BASE MC","IDENTITY")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"prompt.json"
            save_prompt_config(config,path)
            text = compose_system_prompt("BASE CHAT",{
                "character_core":"CHARACTER","relationship":"RELATIONSHIP",
                "persistent_memory":"MEMORY","session_summary":"SESSION",
                "retrieved_memories":"RETRIEVED","mode_notes":"TOOLS"
            },config_path=path)
        tokens=["BASE CHAT","CHARACTER","RELATIONSHIP","MEMORY","SESSION","RETRIEVED","TOOLS","IDENTITY"]
        self.assertEqual([text.index(x) for x in tokens],sorted(text.index(x) for x in tokens))
    def test_custom_reorder_is_honoured(self):
        config=default_prompt_config("BASE","MC","IDENTITY")
        char=next(x for x in config["sections"] if x["id"]=="character_core")
        relationship=next(x for x in config["sections"] if x["id"]=="relationship")
        config["sections"].remove(char)
        config["sections"].insert(config["sections"].index(relationship),char)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prompt.json"; save_prompt_config(config,path)
            text=compose_system_prompt("BASE",{"character_core":"CHARACTER","relationship":"RELATIONSHIP"},config_path=path)
        self.assertLess(text.index("CHARACTER"),text.index("RELATIONSHIP"))
    def test_disabled_dynamic_and_custom_text(self):
        config=default_prompt_config("BASE","MC","IDENTITY")
        next(x for x in config["sections"] if x["id"]=="relationship")["enabled"]=False
        config["sections"].append({"id":"custom_note","name":"Custom","kind":"custom","scope":"all","enabled":True,"content":"CUSTOM"})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prompt.json"; save_prompt_config(config,path)
            text=compose_system_prompt("BASE",{"relationship":"RELATIONSHIP"},config_path=path)
        self.assertNotIn("RELATIONSHIP",text); self.assertIn("CUSTOM",text)
    def test_chat_and_minecraft_scopes(self):
        config=default_prompt_config("CHAT ONLY","MC ONLY","IDENTITY")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prompt.json"; save_prompt_config(config,path)
            chat=compose_system_prompt("CHAT ONLY",{},scope="chat",config_path=path)
            mc=compose_system_prompt("MC ONLY",{},scope="minecraft",config_path=path)
        self.assertIn("CHAT ONLY",chat); self.assertNotIn("MC ONLY",chat)
        self.assertIn("MC ONLY",mc); self.assertNotIn("CHAT ONLY",mc)
    def test_config_loads_from_disk(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"prompt.json"; save_prompt_config(default_prompt_config("BASE","MC","ID"),path)
            loaded=load_prompt_config(path)
        self.assertEqual(loaded["version"],1)
        self.assertTrue(any(x["id"]=="character_identity" for x in loaded["sections"]))

if __name__=="__main__": unittest.main()
