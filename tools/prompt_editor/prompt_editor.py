#!/usr/bin/env python3
"""Standalone editor for V's ordered system prompt."""
from __future__ import annotations
import sys
import uuid
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from prompt_manager import STRUCTURAL_SECTION_ORDER, PINNED_SECTION_IDS, load_prompt_config, save_prompt_config

KIND_LABELS={"text":"Текст","dynamic":"Динамический","custom":"Свой блок"}
SCOPE_LABELS={"all":"Все режимы","chat":"Чат","minecraft":"Minecraft"}

class PromptEditor:
    def __init__(self,root:tk.Tk)->None:
        self.root=root; self.config=load_prompt_config(); self.current_id=None
        self._loading=False; self._dirty=False
        root.title("V — редактор системного промпта"); root.geometry("1360x850"); root.minsize(1000,660)
        self._build_ui(); self._refresh_tree(select_first=True); root.protocol("WM_DELETE_WINDOW",self.close)

    def _build_ui(self):
        outer=ttk.Frame(self.root,padding=12); outer.pack(fill="both",expand=True)
        head=ttk.Frame(outer); head.pack(fill="x",pady=(0,8))
        ttk.Label(head,text="Промпт V",font=("Segoe UI",14,"bold")).pack(side="left")
        ttk.Label(head,text="ПОРЯДОК СЛОЁВ → SYSTEM MESSAGE").pack(side="right")
        ttk.Label(outer,text="Порядок блоков слева задаёт порядок их включения в system message. Identity Core и Runtime Truth закреплены сверху в фиксированном порядке, но каждый можно включать и выключать. Остальные штатные слои можно переставлять между собой; пользовательские блоки всегда остаются ниже встроенных. Динамические блоки заполняются приложением.",wraplength=1250).pack(anchor="w",pady=(0,10))
        panes=ttk.Panedwindow(outer,orient="horizontal"); panes.pack(fill="both",expand=True)
        left=ttk.Frame(panes,padding=(0,0,8,0)); right=ttk.Frame(panes,padding=(8,0,0,0)); panes.add(left,weight=3); panes.add(right,weight=5)
        self.tree=ttk.Treeview(left,columns=("kind","scope","enabled"),show="tree headings",selectmode="browse")
        self.tree.heading("#0",text="Слой"); self.tree.column("#0",width=290,minwidth=170,stretch=True)
        for key,label,width in (("kind","Тип",90),("scope","Область",95),("enabled","Активен",65)):
            self.tree.heading(key,text=label); self.tree.column(key,width=width,minwidth=55,stretch=False)
        self.tree.pack(fill="both",expand=True); self.tree.bind("<<TreeviewSelect>>",self._on_select); self.tree.bind("<Double-1>",self._toggle)
        row=ttk.Frame(left); row.pack(fill="x",pady=(8,0))
        ttk.Button(row,text="↑ Выше",command=lambda:self._move(-1)).pack(side="left",fill="x",expand=True)
        ttk.Button(row,text="↓ Ниже",command=lambda:self._move(1)).pack(side="left",fill="x",expand=True,padx=(6,0))
        row2=ttk.Frame(left); row2.pack(fill="x",pady=(6,0))
        ttk.Button(row2,text="Вкл./выкл.",command=self._toggle).pack(side="left",fill="x",expand=True)
        ttk.Button(row2,text="Добавить блок",command=self._add).pack(side="left",fill="x",expand=True,padx=(6,0))
        ttk.Button(row2,text="Удалить свой",command=self._delete).pack(side="left",fill="x",expand=True,padx=(6,0))
        ttk.Label(right,text="Содержимое слоя",font=("Segoe UI",13,"bold")).pack(anchor="w",pady=(0,7))
        self.meta=tk.StringVar(); ttk.Label(right,textvariable=self.meta).pack(anchor="w",pady=(0,7))
        meta=ttk.Frame(right); meta.pack(fill="x",pady=(0,7))
        ttk.Label(meta,text="Название:").pack(side="left")
        self.name=tk.StringVar(); self.name_entry=ttk.Entry(meta,textvariable=self.name); self.name_entry.pack(side="left",fill="x",expand=True,padx=(6,12))
        ttk.Label(meta,text="Область:").pack(side="left")
        self.scope=tk.StringVar(); self.scope_combo=ttk.Combobox(meta,textvariable=self.scope,state="readonly",width=15,values=list(SCOPE_LABELS.values())); self.scope_combo.pack(side="left")
        self.name.trace_add("write",self._metadata_changed); self.scope_combo.bind("<<ComboboxSelected>>",self._metadata_changed)
        edit=ttk.Frame(right); edit.pack(fill="both",expand=True)
        self.text=tk.Text(edit,wrap="word",undo=True,font=("Consolas",10),padx=10,pady=9)
        scroll=ttk.Scrollbar(edit,orient="vertical",command=self.text.yview); self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left",fill="both",expand=True); scroll.pack(side="right",fill="y"); self.text.bind("<<Modified>>",self._text_changed)
        self._install_clipboard_controls()
        footer=ttk.Frame(outer); footer.pack(fill="x",pady=(10,0))
        self.status=tk.StringVar(value="Сохранённые изменения применяются к новым обращениям V без перезапуска.")
        ttk.Label(footer,textvariable=self.status).pack(side="left",fill="x",expand=True)
        ttk.Button(footer,text="Перечитать",command=self._reload).pack(side="right")
        ttk.Button(footer,text="Сохранить",command=self._save).pack(side="right",padx=(0,8))

    def _install_clipboard_controls(self):
        """Add explicit clipboard shortcuts and a context menu for the prompt text."""
        self.text_menu=tk.Menu(self.root,tearoff=False)
        self.text_menu.add_command(label="Копировать",accelerator="Ctrl+C",command=self._copy_text)
        self.text_menu.add_command(label="Вырезать",accelerator="Ctrl+X",command=self._cut_text)
        self.text_menu.add_command(label="Вставить",accelerator="Ctrl+V",command=self._paste_text)
        self.text_menu.add_separator()
        self.text_menu.add_command(label="Выделить всё",accelerator="Ctrl+A",command=self._select_all_text)

        self.text.bind("<Control-c>",self._copy_shortcut)
        self.text.bind("<Control-x>",self._cut_shortcut)
        self.text.bind("<Control-v>",self._paste_shortcut)
        self.text.bind("<Control-a>",self._select_all_shortcut)
        self.text.bind("<Control-Insert>",self._copy_shortcut)
        self.text.bind("<Shift-Insert>",self._paste_shortcut)
        self.text.bind("<Shift-Delete>",self._cut_shortcut)
        self.text.bind("<Button-3>",self._show_text_menu)

    def _copy_text(self):
        try:
            selected=self.text.get("sel.first","sel.last")
            self.root.clipboard_clear()
            self.root.clipboard_append(selected)
            self.root.update_idletasks()
            return True
        except tk.TclError:
            return False

    def _cut_text(self):
        if str(self.text.cget("state"))=="disabled":
            return False
        if not self._copy_text():
            return False
        try:
            self.text.delete("sel.first","sel.last")
            return True
        except tk.TclError:
            return False

    def _paste_text(self):
        if str(self.text.cget("state"))=="disabled":
            return False
        try:
            pasted=self.root.clipboard_get()
            if not pasted:
                return False
            if self.text.tag_ranges("sel"):
                self.text.delete("sel.first","sel.last")
            self.text.insert("insert",pasted)
            self.text.see("insert")
            return True
        except tk.TclError:
            return False

    def _select_all_text(self):
        if not self.text.get("1.0","end-1c"):
            return False
        self.text.tag_add("sel","1.0","end-1c")
        self.text.mark_set("insert","end-1c")
        self.text.focus_set()
        return True

    def _copy_shortcut(self,_event=None):
        self._copy_text()
        return "break"

    def _cut_shortcut(self,_event=None):
        self._cut_text()
        return "break"

    def _paste_shortcut(self,_event=None):
        self._paste_text()
        return "break"

    def _select_all_shortcut(self,_event=None):
        self._select_all_text()
        return "break"

    def _show_text_menu(self,event):
        has_selection=bool(self.text.tag_ranges("sel"))
        editable=str(self.text.cget("state"))!="disabled"
        self.text_menu.entryconfigure("Копировать",state="normal" if has_selection else "disabled")
        self.text_menu.entryconfigure("Вырезать",state="normal" if editable and has_selection else "disabled")
        self.text_menu.entryconfigure("Вставить",state="normal" if editable else "disabled")
        self.text_menu.entryconfigure("Выделить всё",state="normal" if self.text.get("1.0","end-1c") else "disabled")
        try:
            self.text_menu.tk_popup(event.x_root,event.y_root)
        finally:
            self.text_menu.grab_release()
        return "break"

    def _sections(self): return self.config["sections"]
    def _selected(self): return next((x for x in self._sections() if x["id"]==self.current_id),None)
    def _store_current(self):
        s=self._selected()
        if not s:return
        if s["kind"] in {"text","custom"}: s["content"]=self.text.get("1.0","end-1c")
        if s["kind"]=="custom":
            s["name"]=self.name.get().strip()[:120] or s["id"]
            s["scope"]=next((k for k,v in SCOPE_LABELS.items() if v==self.scope.get()),"all")
        self._dirty=True
    def _refresh_tree(self,select_first=False):
        selected=self.current_id
        for item in self.tree.get_children(""): self.tree.delete(item)
        for i,s in enumerate(self._sections(),1):
            self.tree.insert("","end",iid=s["id"],text=f"{i:02d}  {s['name']}",values=(KIND_LABELS[s["kind"]],SCOPE_LABELS[s["scope"]],"Да" if s["enabled"] else "Нет"))
        target=selected if selected and self.tree.exists(selected) else None
        if target is None and select_first:
            children=self.tree.get_children(""); target=children[0] if children else None
        if target:self.tree.selection_set(target); self.tree.focus(target); self._show(target)
    def _show(self,section_id):
        s=next((x for x in self._sections() if x["id"]==section_id),None)
        if not s:return
        self.current_id=section_id; self._loading=True
        self.name.set(s["name"]); self.scope.set(SCOPE_LABELS[s["scope"]])
        self.name_entry.configure(state="normal" if s["kind"]=="custom" else "disabled")
        self.scope_combo.configure(state="readonly" if s["kind"]=="custom" else "disabled")
        self.text.configure(state="normal"); self.text.delete("1.0","end")
        if s["kind"]=="dynamic":
            self.text.insert("1.0","Динамический слой формируется приложением во время работы. Его можно перемещать и включать/выключать. Содержимое поступает из Character Core, памяти, сессии или инструкций текущего режима.")
            self.text.configure(state="disabled")
        else:self.text.insert("1.0",s.get("content",""))
        self.text.edit_modified(False); self._loading=False
        self.meta.set(f"ID: {section_id} | Тип: {KIND_LABELS[s['kind']]} | {'включён' if s['enabled'] else 'отключён'}")
        if section_id in PINNED_SECTION_IDS:
            self.status.set("Фундаментальный слой: закреплён сверху; включение/выключение доступно кнопкой «Вкл./выкл.».")
        else:
            self.status.set("Динамический слой формируется приложением." if s["kind"]=="dynamic" else "Изменения сохраняются кнопкой «Сохранить».")
    def _on_select(self,_event=None):
        items=self.tree.selection()
        if not items:return
        if self.current_id and self.current_id!=items[0]:self._store_current()
        self._show(items[0])
    def _text_changed(self,_event=None):
        if self._loading or not self.text.edit_modified():return
        self._dirty=True; self.text.edit_modified(False)
    def _metadata_changed(self,*_args):
        if not self._loading:self._dirty=True
    def _select(self,id):
        if self.tree.exists(id):
            self.tree.selection_set(id); self.tree.focus(id); self.tree.see(id); self._show(id)
    def _move(self,delta):
        picked=self.tree.selection()
        if not picked:return
        self._store_current(); items=self._sections()
        i=next((n for n,s in enumerate(items) if s["id"]==picked[0]),-1); j=i+delta
        if i<0 or j<0 or j>=len(items):return
        section_id=picked[0]
        is_builtin=section_id in STRUCTURAL_SECTION_ORDER
        if section_id in PINNED_SECTION_IDS or j < len(PINNED_SECTION_IDS):
            messagebox.showinfo("Фундаментальные слои","Identity Core и Runtime Truth закреплены сверху. Остальные штатные слои можно переставлять ниже них.",parent=self.root)
            return
        if (is_builtin and j >= len(STRUCTURAL_SECTION_ORDER)) or (not is_builtin and j < len(STRUCTURAL_SECTION_ORDER)):
            messagebox.showinfo("Границы слоёв","Встроенные слои можно переставлять между собой, но нельзя перемещать в пользовательскую область. Свои блоки можно переставлять только среди других пользовательских блоков.",parent=self.root)
            return
        items[i],items[j]=items[j],items[i]; self._dirty=True; self._refresh_tree(); self._select(picked[0])
    def _toggle(self,_event=None):
        picked=self.tree.selection()
        if not picked:return
        self._store_current(); s=next(x for x in self._sections() if x["id"]==picked[0]); s["enabled"]=not s["enabled"]
        self._dirty=True; self._refresh_tree(); self._select(picked[0])
    def _add(self):
        title=simpledialog.askstring("Новый слой","Название блока:",parent=self.root)
        if not title or not title.strip():return
        self._store_current(); sid="custom_"+uuid.uuid4().hex[:10]
        self._sections().append({"id":sid,"name":title.strip()[:120],"kind":"custom","scope":"all","enabled":True,"content":""})
        self._dirty=True; self._refresh_tree(); self._select(sid)
    def _delete(self):
        s=self._selected()
        if not s:return
        if s["kind"]!="custom":
            messagebox.showinfo("Системный слой","Удалять можно только собственные блоки. Системные можно отключить.",parent=self.root); return
        if not messagebox.askyesno("Удалить",f"Удалить «{s['name']}»?",parent=self.root):return
        self._sections().remove(s); self.current_id=None; self._dirty=True; self._refresh_tree(select_first=True)
    def _save(self):
        self._store_current()
        try:self.config=save_prompt_config(self.config)
        except Exception as e:messagebox.showerror("Сохранение не удалось",str(e),parent=self.root); return
        self._dirty=False; self._refresh_tree()
        if self.current_id:self._select(self.current_id)
        self.status.set("Сохранено. Новые запросы будут собираться по этому порядку.")
    def _reload(self):
        if self._dirty and not messagebox.askyesno("Отбросить изменения","Несохранённые изменения будут потеряны. Продолжить?",parent=self.root):return
        self.config=load_prompt_config(); self.current_id=None; self._dirty=False; self._refresh_tree(select_first=True)
    def close(self):
        if self._dirty and not messagebox.askyesno("Несохранённые изменения","Закрыть и отбросить несохранённые изменения?",parent=self.root):return
        self.root.destroy()

def main():
    root=tk.Tk(); PromptEditor(root); root.mainloop(); return 0
if __name__=="__main__": raise SystemExit(main())
