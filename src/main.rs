extern crate glutin_window;
extern crate graphics;
extern crate opengl_graphics;
extern crate piston;

use std::f64::consts::PI;
use std::time::Instant;

use clap::Parser;
use clap_derive::ValueEnum;
use colors_transform::{Color, Hsl, Rgb};
use glutin_window::GlutinWindow as Window;
use graphics::types::Matrix2d;
use graphics::{CircleArc, DrawState, Ellipse, Line};
use opengl_graphics::{GlGraphics, OpenGL};
use piston::event_loop::{EventSettings, Events};
use piston::input::{RenderArgs, RenderEvent};
use piston::window::WindowSettings;
use piston::{UpdateArgs, UpdateEvent};
use rayon::prelude::*;

mod compile_pngs;

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Quality {
    // High - 3, Medium - 2, Low - 1
    #[value(alias = "3")]
    High = 3,
    #[value(alias = "2")]
    Medium = 2,
    #[value(alias = "1")]
    Low = 1,
}

#[derive(Clone, Copy, ValueEnum)]
enum VaryingType {
    Angle = 0,
    Length1 = 1,
    Length2 = 2,
    Mass1 = 3,
    Mass2 = 4,
}

#[derive(Clone, Copy)]
struct Pendulum {
    r1: f64,
    r2: f64,
    m1: f64,
    m2: f64,
    a1: f64,
    a2: f64,
    a1_v: f64,
    a2_v: f64,
    color: Rgb,
}

#[derive(Clone, Copy, Parser)]
#[command(about = "A double-pendulum renderer")]
struct Settings {
    /// Number of pendulums to simulate.
    #[arg(
        short = 'p',
        long = "pendulums",
        visible_short_alias = 'n',
        default_value = "50000"
    )]
    amt_pend: usize,
    /// Choose what to initially vary among the pendulums.
    #[arg(short, long = "vary", default_value = "angle")]
    varying: VaryingType,
    /// Angle separation between pendulums.
    #[arg(short = 's', long = "separation", default_value = "0.1")]
    amt_sep: f64,
    /// Max mass of pendulum 1
    #[arg(long = "mass1", alias = "m1", default_value = "10")]
    max_m1: f64,
    /// Max mass of pendulum 2
    #[arg(long = "mass2", alias = "m2", default_value = "10")]
    max_m2: f64,
    /// Length of inner pendulum
    #[arg(long = "radius1", alias = "r1", default_value = "125")]
    r1: f64,
    /// Length of outer pendulum
    #[arg(long = "radius2", alias = "r2", default_value = "125")]
    r2: f64,
    /// Position multiplier, magnification --mag, --magnification
    #[arg(long, alias = "magnification", default_value = "2")]
    mag: f64,
    /// Strength of gravity g, gravity
    #[arg(short, long = "gravity", default_value = "0.1")]
    g: f64,
    /// Transparency of each pendulum. pt, transparency
    #[arg(long = "transparency", alias = "pt", default_value = "0.05")]
    pend_transp: f64,
    /// Line width of each pendulum. pw, width
    #[arg(long = "width", alias = "pw", default_value = "1.5")]
    pend_width: f64,
    /// Speed of the simulation. speed
    #[arg(short, long, default_value = "1")]
    speed: f64,
    /// Quality of the pendulums. -q -quality
    #[arg(short, long, default_value = "low")]
    quality: Quality,
}

impl Pendulum {
    // Constructor
    fn new(d: f64, d2: f64, r1i: f64, r2i: f64, m1i: f64, m2i: f64, color: Rgb) -> Pendulum {
        Pendulum {
            r1: r1i,
            r2: r2i,
            m1: m1i,
            m2: m2i,
            a1: PI / d,
            a2: PI / d2,
            a1_v: 0.0,
            a2_v: 0.0,
            color,
        }
    }

    fn update(&mut self, settings: Settings) {
        let a1 = self.a1;
        let a2 = self.a2;
        let a1_v = self.a1_v;
        let a2_v = self.a2_v;
        let r1 = self.r1;
        let r2 = self.r2;
        let m1 = self.m1;
        let m2 = self.m2;
        let g = settings.g;

        let mut num1 = -g * (2.0 * m1 + m2) * (a1);
        let mut num2 = -m2 * g * (a1 - 2.0 * a2).sin();
        let mut num3 = -2.0 * (a1 - a2).sin() * m2;
        let mut num4 = a2_v * a2_v * r2 + a1_v * a1_v * r1 * (a1 - a2).cos();
        let mut den = r1 * (2.0 * m1 + m2 - m2 * (2.0 * a1 - 2.0 * a2).cos());
        let a1_a = (num1 + num2 + num3 * num4) / den;

        num1 = 2.0 * (a1 - a2).sin();
        num2 = a1_v * a1_v * r1 * (m1 + m2);
        num3 = g * (m1 + m2) * (a1).cos();
        num4 = a2_v * a2_v * r2 * m2 * (a1 - a2).cos();
        den = r2 * (2.0 * m1 + m2 - m2 * (2.0 * a1 - 2.0 * a2).cos());
        let a2_a = (num1 * (num2 + num3 + num4)) / den;

        self.a1_v += a1_a * settings.speed;
        self.a2_v += a2_a * settings.speed;
        self.a1 += a1_v * settings.speed;
        self.a2 += a2_v * settings.speed;
    }

    fn draw(self, settings: Settings, transform: Matrix2d, gl: &mut GlGraphics) {
        let a1 = self.a1;
        let a2 = self.a2;
        let r1 = self.r1;
        let r2 = self.r2;
        let m1 = self.m1;
        let m2 = self.m2;

        let x1 = r1 * a1.sin();
        let y1 = r1 * a1.cos();

        let x2 = x1 + r2 * a2.sin();
        let y2 = y1 + r2 * a2.cos();

        let line_t = Line::new(
            [
                self.color.get_red() as f32 / 255.0,
                self.color.get_blue() as f32 / 255.0,
                self.color.get_green() as f32 / 255.0,
                settings.pend_transp as f32,
            ],
            settings.pend_width,
        );

        let mag = settings.mag;

        line_t.draw(
            [0.0, 0.0, x1 * mag, y1 * mag],
            &DrawState::default(),
            transform,
            gl,
        );
        line_t.draw(
            [x1 * mag, y1 * mag, x2 * mag, y2 * mag],
            &DrawState::default(),
            transform,
            gl,
        );

        if settings.quality == Quality::Medium {
            // Draw a circle at the middle and end of the pend depending on mass
            let circle_t = Ellipse::new([
                self.color.get_red() / 255.0,
                self.color.get_blue() / 255.0,
                self.color.get_green() / 255.0,
                settings.pend_transp as f32,
            ]);
            circle_t.draw(
                [x1 * mag - (m1 / 2.0), y1 * mag - (m1 / 2.0), m1, m1],
                &DrawState::default(),
                transform,
                gl,
            );
            circle_t.draw(
                [x2 * mag - (m2 / 2.0), y2 * mag - (m2 / 2.0), m2, m2],
                &DrawState::default(),
                transform,
                gl,
            );
        } else if settings.quality == Quality::High {
            let circle_t = Ellipse::new([
                self.color.get_red() / 255.0,
                self.color.get_blue() / 255.0,
                self.color.get_green() / 255.0,
                settings.pend_transp as f32,
            ]);
            let bl_circle_t = CircleArc::new(
                [0.0, 0.0, 0.0, settings.pend_transp as f32],
                0.0,
                0.0,
                2.0 * PI,
            );
            circle_t.draw(
                [x1 * mag - (m1 / 2.0), y1 * mag - (m1 / 2.0), m1, m1],
                &DrawState::default(),
                transform,
                gl,
            );
            circle_t.draw(
                [x2 * mag - (m2 / 2.0), y2 * mag - (m2 / 2.0), m2, m2],
                &DrawState::default(),
                transform,
                gl,
            );
            bl_circle_t.draw(
                [x1 * mag - (m1 / 2.0), y1 * mag - (m1 / 2.0), m1, m1],
                &DrawState::default(),
                transform,
                gl,
            );
            bl_circle_t.draw(
                [x2 * mag - (m2 / 2.0), y2 * mag - (m2 / 2.0), m2, m2],
                &DrawState::default(),
                transform,
                gl,
            );
        }
    }
}

pub struct App {
    gl: GlGraphics,
    pends: Vec<Pendulum>,
    settings: Settings,
    fps_counter: u32,
    last_update: Instant,
}

impl App {
    fn render(&mut self, args: &RenderArgs) {
        use graphics::*;

        let (mid_x, mid_y) = (args.window_size[0] / 2.0, args.window_size[1] / 2.0);

        self.gl.draw(args.viewport(), |c, gl| {
            // Clear the screen.
            clear([0.2, 0.2, 0.2, 1.0], gl);

            for pend in self.pends.iter() {
                let new_transform = c.transform.trans(mid_x, mid_y);

                pend.draw(self.settings, new_transform, gl);
            }
        });
    }

    // Update function to print the fps to the console.
    fn update(&mut self, _args: &UpdateArgs) {
        if (self.fps_counter % 10) == 0 {
            let now = Instant::now();
            let elapsed = now.duration_since(self.last_update);
            let fps = 10.0 / elapsed.as_secs_f64();
            println!("FPS: {}", fps);
            self.last_update = now;
        }
        self.pends
            .par_iter_mut()
            .for_each(|pend| pend.update(self.settings));
        self.fps_counter += 1;
    }
}

pub fn main() {
    let settings = Settings::parse();

    // Init the pendulums
    let mut pends = Vec::new();
    for i in 0..settings.amt_pend {
        match settings.varying {
            VaryingType::Angle => {
                pends.push(Pendulum::new(
                    -2.0 + (i as f64 * (settings.amt_sep / settings.amt_pend as f64)),
                    -2.0 + (i as f64 * (settings.amt_sep / settings.amt_pend as f64)),
                    settings.r1,
                    settings.r2,
                    settings.max_m1,
                    settings.max_m2,
                    Hsl::from(
                        i as f32 * (360.0 / settings.amt_pend as f32),
                        100.0f32,
                        50.0f32,
                    )
                    .to_rgb(),
                ));
            }
            VaryingType::Length1 => {
                pends.push(Pendulum::new(
                    -2.0,
                    -2.0,
                    settings.r1 + (i as f64 * (settings.max_m1 / settings.amt_pend as f64)),
                    settings.r2,
                    settings.max_m1,
                    settings.max_m2,
                    Hsl::from(
                        i as f32 * (360.0 / settings.amt_pend as f32),
                        100.0f32,
                        50.0f32,
                    )
                    .to_rgb(),
                ));
            }
            VaryingType::Length2 => {
                pends.push(Pendulum::new(
                    -2.0,
                    -2.0,
                    settings.r1,
                    settings.r2 + (i as f64 * (settings.max_m2 / settings.amt_pend as f64)),
                    settings.max_m1,
                    settings.max_m2,
                    Hsl::from(
                        i as f32 * (360.0 / settings.amt_pend as f32),
                        100.0f32,
                        50.0f32,
                    )
                    .to_rgb(),
                ));
            }
            VaryingType::Mass1 => {
                pends.push(Pendulum::new(
                    -2.0,
                    -2.0,
                    settings.r1,
                    settings.r2,
                    i as f64 * (settings.max_m1 / settings.amt_pend as f64),
                    settings.max_m2,
                    Hsl::from(
                        i as f32 * (360.0 / settings.amt_pend as f32),
                        100.0f32,
                        50.0f32,
                    )
                    .to_rgb(),
                ));
            }
            VaryingType::Mass2 => {
                pends.push(Pendulum::new(
                    -2.0,
                    -2.0,
                    settings.r1,
                    settings.r2,
                    settings.max_m1,
                    i as f64 * (settings.max_m2 / settings.amt_pend as f64),
                    Hsl::from(
                        i as f32 * (360.0 / settings.amt_pend as f32),
                        100.0f32,
                        50.0f32,
                    )
                    .to_rgb(),
                ));
            }
        }
    }

    let opengl = OpenGL::V3_2;

    // Create a Glutin window.
    let mut window: Window = WindowSettings::new(
        format!(
            "Double Pendulum Simulator! [{} pends, {} deg]",
            settings.amt_pend, settings.amt_sep
        ),
        [600, 600],
    )
    .graphics_api(opengl)
    .exit_on_esc(true)
    .build()
    .unwrap();

    // Create and run the app
    let mut app = App {
        gl: GlGraphics::new(opengl),
        pends,
        settings,
        fps_counter: 0,
        last_update: Instant::now(),
    };

    // Event Loop
    let mut event_settings = EventSettings::new();
    event_settings.ups = 60;
    event_settings.max_fps = 60;
    let mut events = Events::new(event_settings);
    while let Some(e) = events.next(&mut window) {
        if let Some(args) = e.render_args() {
            app.render(&args);
        }

        if let Some(args) = e.update_args() {
            app.update(&args);
        }
    }
}
