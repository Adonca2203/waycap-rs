//! Minimal libva FFI for one operation: import a captured DMA-BUF as a VA-API surface
//! and blit it through `VAEntrypointVideoProc` into a destination surface the caller
//! already owns (e.g. a surface from an ffmpeg VA-API encoder's pool).

use std::os::raw::{c_int, c_uint, c_void};
use std::os::unix::io::RawFd;
use std::ptr::null_mut;

use crate::types::error::{Result, WaycapError};

pub type VADisplay = *mut c_void;
pub type VAStatus = c_int;
type VAGenericID = c_uint;
pub type VASurfaceID = VAGenericID;
type VAContextID = VAGenericID;
type VAConfigID = VAGenericID;
type VABufferID = VAGenericID;
type VAProfile = c_int;
type VAEntrypoint = c_uint;
type VAConfigAttribType = c_uint;
type VASurfaceAttribType = c_uint;
type VABufferType = c_uint;
type VAGenericValueType = c_uint;
type VAProcColorStandardType = c_uint;
type VAProcMode = c_uint;

const VA_STATUS_SUCCESS: VAStatus = 0;

const VA_RT_FORMAT_YUV420: c_uint = 0x0000_0001;
const VA_RT_FORMAT_RGB32: c_uint = 0x0002_0000;

const VA_PROFILE_NONE: VAProfile = -1;
const VA_ENTRYPOINT_VIDEO_PROC: VAEntrypoint = 10;
const VA_CONFIG_ATTRIB_RT_FORMAT: VAConfigAttribType = 0;
const VA_BUFFER_TYPE_PROC_PIPELINE_PARAMETER: VABufferType = 41;

const VA_SURFACE_ATTRIB_MEMORY_TYPE: VASurfaceAttribType = 6;
const VA_SURFACE_ATTRIB_EXTERNAL_BUFFER_DESCRIPTOR: VASurfaceAttribType = 7;
const VA_SURFACE_ATTRIB_SETTABLE: u32 = 2;
const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: c_uint = 1 << 30;

const VA_GENERIC_VALUE_TYPE_INTEGER: VAGenericValueType = 1;
const VA_GENERIC_VALUE_TYPE_POINTER: VAGenericValueType = 3;

pub const VA_FOURCC_NV12: u32 = 0x3231564e;
pub const VA_FOURCC_RGBA: u32 = 0x41424752;
pub const VA_FOURCC_RGBX: u32 = 0x58424752;
pub const VA_FOURCC_BGRA: u32 = 0x41524742;
pub const VA_FOURCC_BGRX: u32 = 0x58524742;
pub const VA_FOURCC_ARGB: u32 = 0x42475241;
pub const VA_FOURCC_XRGB: u32 = 0x42475258;

#[repr(C)]
pub struct AVVAAPIDeviceContext {
    pub display: VADisplay,
    pub driver_quirks: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
union VAGenericValueUnion {
    i: i32,
    f: f32,
    p: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VAGenericValue {
    type_: VAGenericValueType,
    value: VAGenericValueUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VASurfaceAttrib {
    type_: VASurfaceAttribType,
    flags: u32,
    value: VAGenericValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VAConfigAttrib {
    type_: VAConfigAttribType,
    value: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VADRMPRIMESurfaceDescriptorObject {
    fd: c_int,
    size: u32,
    drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VADRMPRIMESurfaceDescriptorLayer {
    drm_format: u32,
    num_planes: u32,
    object_index: [u32; 4],
    offset: [u32; 4],
    pitch: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VADRMPRIMESurfaceDescriptor {
    fourcc: u32,
    width: u32,
    height: u32,
    num_objects: u32,
    objects: [VADRMPRIMESurfaceDescriptorObject; 4],
    num_layers: u32,
    layers: [VADRMPRIMESurfaceDescriptorLayer; 4],
}

#[repr(C)]
struct VARectangle {
    x: i16,
    y: i16,
    width: u16,
    height: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VAProcColorProperties {
    chroma_sample_location: u8,
    color_range: u8,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    reserved: [u8; 3],
}

impl Default for VAProcColorProperties {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
struct VAProcPipelineParameterBuffer {
    surface: VASurfaceID,
    surface_region: *const VARectangle,
    surface_color_standard: VAProcColorStandardType,
    output_region: *const VARectangle,
    output_background_color: u32,
    output_color_standard: VAProcColorStandardType,
    pipeline_flags: u32,
    filter_flags: u32,
    filters: *mut VABufferID,
    num_filters: u32,
    forward_references: *mut VASurfaceID,
    num_forward_references: u32,
    backward_references: *mut VASurfaceID,
    num_backward_references: u32,
    rotation_state: u32,
    blend_state: *const c_void,
    mirror_state: u32,
    additional_outputs: *mut VASurfaceID,
    num_additional_outputs: u32,
    input_surface_flag: u32,
    output_surface_flag: u32,
    input_color_properties: VAProcColorProperties,
    output_color_properties: VAProcColorProperties,
    processing_mode: VAProcMode,
    output_hdr_metadata: *mut c_void,
    va_reserved: [u32; 16],
}

#[link(name = "va")]
unsafe extern "C" {
    fn vaCreateConfig(
        dpy: VADisplay,
        profile: VAProfile,
        entrypoint: VAEntrypoint,
        attrib_list: *mut VAConfigAttrib,
        num_attribs: c_int,
        config_id: *mut VAConfigID,
    ) -> VAStatus;
    fn vaDestroyConfig(dpy: VADisplay, config_id: VAConfigID) -> VAStatus;
    fn vaCreateContext(
        dpy: VADisplay,
        config_id: VAConfigID,
        picture_width: c_int,
        picture_height: c_int,
        flag: c_int,
        render_targets: *mut VASurfaceID,
        num_render_targets: c_int,
        context: *mut VAContextID,
    ) -> VAStatus;
    fn vaDestroyContext(dpy: VADisplay, context: VAContextID) -> VAStatus;
    fn vaCreateSurfaces(
        dpy: VADisplay,
        format: c_uint,
        width: c_uint,
        height: c_uint,
        surfaces: *mut VASurfaceID,
        num_surfaces: c_uint,
        attrib_list: *mut c_void,
        num_attribs: c_uint,
    ) -> VAStatus;
    fn vaDestroySurfaces(dpy: VADisplay, surfaces: *mut VASurfaceID, num_surfaces: c_int)
        -> VAStatus;
    fn vaCreateBuffer(
        dpy: VADisplay,
        context: VAContextID,
        type_: VABufferType,
        size: c_uint,
        num_elements: c_uint,
        data: *mut c_void,
        buf_id: *mut VABufferID,
    ) -> VAStatus;
    fn vaDestroyBuffer(dpy: VADisplay, buffer_id: VABufferID) -> VAStatus;
    fn vaBeginPicture(dpy: VADisplay, context: VAContextID, render_target: VASurfaceID)
        -> VAStatus;
    fn vaRenderPicture(
        dpy: VADisplay,
        context: VAContextID,
        buffers: *mut VABufferID,
        num_buffers: c_int,
    ) -> VAStatus;
    fn vaEndPicture(dpy: VADisplay, context: VAContextID) -> VAStatus;
}

fn check(status: VAStatus, what: &str) -> Result<()> {
    if status != VA_STATUS_SUCCESS {
        return Err(WaycapError::Encoding(format!(
            "{what} failed: VAStatus {status}"
        )));
    }
    Ok(())
}

/// Maps the RT format (YUV420 vs RGB32) a VA fourcc is allocated as.
fn rt_format_for_fourcc(fourcc: u32) -> Option<c_uint> {
    match fourcc {
        VA_FOURCC_NV12 => Some(VA_RT_FORMAT_YUV420),
        VA_FOURCC_RGBA | VA_FOURCC_RGBX | VA_FOURCC_BGRA | VA_FOURCC_BGRX | VA_FOURCC_ARGB
        | VA_FOURCC_XRGB => Some(VA_RT_FORMAT_RGB32),
        _ => None,
    }
}

/// Drives one `VAEntrypointVideoProc` pipeline on an already-open VA-API display, blitting
/// a freshly-imported DMA-BUF into a destination surface the caller owns every frame.
pub struct VppProcessor {
    display: VADisplay,
    config: VAConfigID,
    context: VAContextID,
}

unsafe impl Send for VppProcessor {}

impl VppProcessor {
    /// `display` must be the same `VADisplay` the destination surfaces (and the encoder's
    /// `hw_frames_ctx`) were created on. `width`/`height` are the encoder's fixed output size.
    pub fn new(display: VADisplay, width: u32, height: u32) -> Result<Self> {
        let mut attrib = VAConfigAttrib {
            type_: VA_CONFIG_ATTRIB_RT_FORMAT,
            value: VA_RT_FORMAT_YUV420,
        };
        let mut config: VAConfigID = 0;
        check(
            unsafe {
                vaCreateConfig(
                    display,
                    VA_PROFILE_NONE,
                    VA_ENTRYPOINT_VIDEO_PROC,
                    &mut attrib,
                    1,
                    &mut config,
                )
            },
            "vaCreateConfig(VPP)",
        )?;

        let mut context: VAContextID = 0;
        if let Err(e) = check(
            unsafe {
                vaCreateContext(
                    display,
                    config,
                    width as c_int,
                    height as c_int,
                    0,
                    null_mut(),
                    0,
                    &mut context,
                )
            },
            "vaCreateContext(VPP)",
        ) {
            unsafe { vaDestroyConfig(display, config) };
            return Err(e);
        }

        Ok(Self {
            display,
            config,
            context,
        })
    }

    /// Imports the DMA-BUF at `fd` (describing a single-object, single-plane buffer, which is
    /// what a compositor hands back for packed RGB screen capture) and blits it into
    /// `dst_surface`, scaling/converting to whatever format and size `dst_surface` already is.
    #[allow(clippy::too_many_arguments)]
    pub fn convert(
        &self,
        fd: RawFd,
        drm_fourcc: u32,
        va_fourcc: u32,
        width: u32,
        height: u32,
        offset: u32,
        pitch: u32,
        modifier: u64,
        dst_surface: VASurfaceID,
    ) -> Result<()> {
        let rt_format = rt_format_for_fourcc(va_fourcc)
            .ok_or_else(|| WaycapError::Encoding(format!("Unsupported VA fourcc {va_fourcc:#x}")))?;

        let mut descriptor = VADRMPRIMESurfaceDescriptor {
            fourcc: va_fourcc,
            width,
            height,
            num_objects: 1,
            objects: [VADRMPRIMESurfaceDescriptorObject {
                fd,
                size: 0,
                drm_format_modifier: modifier,
            }; 4],
            num_layers: 1,
            layers: [VADRMPRIMESurfaceDescriptorLayer {
                drm_format: drm_fourcc,
                num_planes: 1,
                object_index: [0; 4],
                offset: [offset, 0, 0, 0],
                pitch: [pitch, 0, 0, 0],
            }; 4],
        };

        let mut attribs = [
            VASurfaceAttrib {
                type_: VA_SURFACE_ATTRIB_MEMORY_TYPE,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VAGenericValue {
                    type_: VA_GENERIC_VALUE_TYPE_INTEGER,
                    value: VAGenericValueUnion {
                        i: VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2 as i32,
                    },
                },
            },
            VASurfaceAttrib {
                type_: VA_SURFACE_ATTRIB_EXTERNAL_BUFFER_DESCRIPTOR,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VAGenericValue {
                    type_: VA_GENERIC_VALUE_TYPE_POINTER,
                    value: VAGenericValueUnion {
                        p: &mut descriptor as *mut _ as *mut c_void,
                    },
                },
            },
        ];

        let mut src_surface: VASurfaceID = 0;
        check(
            unsafe {
                vaCreateSurfaces(
                    self.display,
                    rt_format,
                    width,
                    height,
                    &mut src_surface,
                    1,
                    attribs.as_mut_ptr() as *mut c_void,
                    attribs.len() as c_uint,
                )
            },
            "vaCreateSurfaces(import)",
        )?;

        let result = self.blit(src_surface, dst_surface);

        let mut to_destroy = [src_surface];
        unsafe { vaDestroySurfaces(self.display, to_destroy.as_mut_ptr(), 1) };

        result
    }

    fn blit(&self, src_surface: VASurfaceID, dst_surface: VASurfaceID) -> Result<()> {
        let mut params = VAProcPipelineParameterBuffer {
            surface: src_surface,
            surface_region: null_mut(),
            surface_color_standard: 0,
            output_region: null_mut(),
            output_background_color: 0,
            output_color_standard: 0,
            pipeline_flags: 0,
            filter_flags: 0,
            filters: null_mut(),
            num_filters: 0,
            forward_references: null_mut(),
            num_forward_references: 0,
            backward_references: null_mut(),
            num_backward_references: 0,
            rotation_state: 0,
            blend_state: null_mut(),
            mirror_state: 0,
            additional_outputs: null_mut(),
            num_additional_outputs: 0,
            input_surface_flag: 0,
            output_surface_flag: 0,
            input_color_properties: VAProcColorProperties::default(),
            output_color_properties: VAProcColorProperties::default(),
            processing_mode: 0,
            output_hdr_metadata: null_mut(),
            va_reserved: [0; 16],
        };

        let mut pipeline_buf: VABufferID = 0;
        check(
            unsafe {
                vaCreateBuffer(
                    self.display,
                    self.context,
                    VA_BUFFER_TYPE_PROC_PIPELINE_PARAMETER,
                    std::mem::size_of::<VAProcPipelineParameterBuffer>() as c_uint,
                    1,
                    &mut params as *mut _ as *mut c_void,
                    &mut pipeline_buf,
                )
            },
            "vaCreateBuffer(VPP pipeline)",
        )?;

        let render = (|| -> Result<()> {
            check(
                unsafe { vaBeginPicture(self.display, self.context, dst_surface) },
                "vaBeginPicture(VPP)",
            )?;
            let render_status =
                unsafe { vaRenderPicture(self.display, self.context, &mut pipeline_buf, 1) };
            let end_status = unsafe { vaEndPicture(self.display, self.context) };
            check(render_status, "vaRenderPicture(VPP)")?;
            check(end_status, "vaEndPicture(VPP)")
        })();

        unsafe { vaDestroyBuffer(self.display, pipeline_buf) };
        render
    }
}

impl Drop for VppProcessor {
    fn drop(&mut self) {
        unsafe {
            vaDestroyContext(self.display, self.context);
            vaDestroyConfig(self.display, self.config);
        }
    }
}
