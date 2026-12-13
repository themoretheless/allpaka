use crate::view::{Downloads, DownloadsVm};
use forma::{
    native_window::{self, NativeApp, NativeKeyEvent, NativeWaker, NativeWindowConfig},
    Runtime,
};
use std::{
    rc::Rc,
    sync::{Arc, OnceLock},
};
use winit::keyboard::{Key, NamedKey};

struct Window {
    form: Downloads,
    vm: Rc<DownloadsVm>,
    waker: Arc<OnceLock<NativeWaker>>,
}

pub fn run(client: crate::control::Client) -> anyhow::Result<()> {
    let waker = Arc::new(OnceLock::<NativeWaker>::new());
    let target = waker.clone();
    let vm = DownloadsVm::connect(client, move || {
        if let Some(waker) = target.get() {
            waker.wake();
        }
    })?;
    let form = Downloads::new(vm.clone()).map_err(anyhow::Error::msg)?;
    let mut config = NativeWindowConfig::application("Allpaka · Модели");
    config.width = vm.window_width.get() as f32;
    config.height = vm.window_height.get() as f32;
    native_window::run(Window { form, vm, waker }, config).map_err(anyhow::Error::msg)
}

impl NativeApp for Window {
    fn update(&mut self, input: &mut dyn FnMut(&mut Runtime)) -> Result<(), String> {
        self.vm.poll();
        self.form.update(input)
    }
    fn inspect(&self, observer: &mut dyn FnMut(&Runtime)) -> Result<(), String> {
        self.form.inspect(observer)
    }
    fn on_dirty(&self, callback: Box<dyn Fn()>) -> Result<(), String> {
        self.form.on_dirty(callback);
        Ok(())
    }
    fn on_waker(&self, waker: NativeWaker) -> Result<(), String> {
        let _ = self.waker.set(waker);
        Ok(())
    }
    fn on_resized(&mut self, width: f32, height: f32, _scale: f32) -> Result<(), String> {
        if width > 0. && height > 0. {
            self.vm.resize(width.round() as i32, height.round() as i32);
            self.form.sync()?;
        }
        Ok(())
    }
    fn on_key_event(&mut self, event: &NativeKeyEvent<'_>) -> Result<bool, String> {
        if !event.pressed || event.composing || event.repeat {
            return Ok(false);
        }
        match event.logical_key {
            Key::Character(c) if event.modifiers.command && c.eq_ignore_ascii_case("f") => {
                self.form.update(|runtime| {
                    if let Some(index) =
                        (0..runtime.control_count()).find(|i| runtime.control_key(*i) == "search")
                    {
                        runtime.focus_control(index);
                        runtime.text_key("a", false, true);
                    }
                })?;
            }
            Key::Character(c)
                if event.modifiers.command && matches!(c.as_str(), "1" | "2" | "3" | "4") =>
            {
                let tab = match c.as_str() {
                    "1" => "catalog",
                    "2" => "queue",
                    "3" => "library",
                    _ => "running",
                };
                self.form.update(|r| {
                    if let Some(index) = (0..r.control_count()).find(|i| r.control_key(*i) == tab) {
                        r.activate_control(index);
                    }
                })?;
            }
            Key::Named(NamedKey::ArrowUp | NamedKey::ArrowDown)
                if !event.modifiers.command && !event.modifiers.alt && !event.modifiers.shift =>
            {
                let next = matches!(event.logical_key, Key::Named(NamedKey::ArrowDown));
                return self.form.update(|r| {
                    let Ok(i) = usize::try_from(r.focused_index()) else {
                        return false;
                    };
                    let key = r.control_key(i);
                    if key != "search" && !key.ends_with(":choice") {
                        return false;
                    }
                    let target = if next {
                        (i + 1..r.control_count()).find(|i| r.control_key(*i).ends_with(":choice"))
                    } else {
                        (0..i)
                            .rev()
                            .find(|i| r.control_key(*i).ends_with(":choice"))
                    };
                    if let Some(index) = target {
                        r.focus_control(index);
                        r.activate_control(index);
                        return true;
                    }
                    false
                });
            }
            Key::Named(NamedKey::Escape) => {
                self.vm.dismiss();
                self.form.sync()?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
