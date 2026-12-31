#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "ns_fast_proto.h"

#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <hailo/hailort.h>
#include <linux/usb/ch9.h>
#include <linux/usb/functionfs.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/reboot.h>
#include <unistd.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Expected little-endian AArch64 target"
#endif
#define cpu_to_le16(x) ((uint16_t)(x))
#define cpu_to_le32(x) ((uint32_t)(x))

struct __attribute__((packed)) ns_ffs_descriptors {
    struct usb_functionfs_descs_head_v2 header;
    uint32_t fs_count;
    uint32_t hs_count;
    uint32_t ss_count;
    struct {
        struct usb_interface_descriptor intf;
        struct usb_endpoint_descriptor_no_audio ep_out;
        struct usb_endpoint_descriptor_no_audio ep_in;
    } __attribute__((packed)) fs_descs, hs_descs;
    struct {
        struct usb_interface_descriptor intf;
        struct usb_endpoint_descriptor_no_audio ep_out;
        struct usb_ss_ep_comp_descriptor ep_out_comp;
        struct usb_endpoint_descriptor_no_audio ep_in;
        struct usb_ss_ep_comp_descriptor ep_in_comp;
    } __attribute__((packed)) ss_descs;
};

#define STR_INTERFACE "NeuralSplice Fast Bulk RPC"

struct __attribute__((packed)) ns_ffs_strings {
    struct usb_functionfs_strings_head header;
    struct {
        uint16_t code;
        char str1[sizeof(STR_INTERFACE)];
    } __attribute__((packed)) lang0;
};

static const struct ns_ffs_descriptors g_descs = {
    .header = {
        .magic = cpu_to_le32(FUNCTIONFS_DESCRIPTORS_MAGIC_V2),
        .length = cpu_to_le32(sizeof(struct ns_ffs_descriptors)),
        .flags = cpu_to_le32(FUNCTIONFS_HAS_FS_DESC | FUNCTIONFS_HAS_HS_DESC | FUNCTIONFS_HAS_SS_DESC),
    },
    .fs_count = cpu_to_le32(3),
    .hs_count = cpu_to_le32(3),
    .ss_count = cpu_to_le32(5),
    .fs_descs = {
        .intf = {
            .bLength = sizeof(struct usb_interface_descriptor),
            .bDescriptorType = USB_DT_INTERFACE,
            .bNumEndpoints = 2,
            .bInterfaceClass = NS_FAST_IFACE_CLASS,
            .bInterfaceSubClass = NS_FAST_IFACE_SUBCLASS,
            .bInterfaceProtocol = NS_FAST_IFACE_PROTOCOL,
            .iInterface = 1,
        },
        .ep_out = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 1 | USB_DIR_OUT,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(64),
        },
        .ep_in = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 2 | USB_DIR_IN,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(64),
        },
    },
    .hs_descs = {
        .intf = {
            .bLength = sizeof(struct usb_interface_descriptor),
            .bDescriptorType = USB_DT_INTERFACE,
            .bNumEndpoints = 2,
            .bInterfaceClass = NS_FAST_IFACE_CLASS,
            .bInterfaceSubClass = NS_FAST_IFACE_SUBCLASS,
            .bInterfaceProtocol = NS_FAST_IFACE_PROTOCOL,
            .iInterface = 1,
        },
        .ep_out = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 1 | USB_DIR_OUT,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(512),
        },
        .ep_in = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 2 | USB_DIR_IN,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(512),
        },
    },
    .ss_descs = {
        .intf = {
            .bLength = sizeof(struct usb_interface_descriptor),
            .bDescriptorType = USB_DT_INTERFACE,
            .bNumEndpoints = 2,
            .bInterfaceClass = NS_FAST_IFACE_CLASS,
            .bInterfaceSubClass = NS_FAST_IFACE_SUBCLASS,
            .bInterfaceProtocol = NS_FAST_IFACE_PROTOCOL,
            .iInterface = 1,
        },
        .ep_out = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 1 | USB_DIR_OUT,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(1024),
        },
        .ep_out_comp = {
            .bLength = sizeof(struct usb_ss_ep_comp_descriptor),
            .bDescriptorType = USB_DT_SS_ENDPOINT_COMP,
            .bMaxBurst = 15,
            .bmAttributes = 0,
            .wBytesPerInterval = 0,
        },
        .ep_in = {
            .bLength = sizeof(struct usb_endpoint_descriptor_no_audio),
            .bDescriptorType = USB_DT_ENDPOINT,
            .bEndpointAddress = 2 | USB_DIR_IN,
            .bmAttributes = USB_ENDPOINT_XFER_BULK,
            .wMaxPacketSize = cpu_to_le16(1024),
        },
        .ep_in_comp = {
            .bLength = sizeof(struct usb_ss_ep_comp_descriptor),
            .bDescriptorType = USB_DT_SS_ENDPOINT_COMP,
            .bMaxBurst = 15,
            .bmAttributes = 0,
            .wBytesPerInterval = 0,
        },
    },
};

static const struct ns_ffs_strings g_strings = {
    .header = {
        .magic = cpu_to_le32(FUNCTIONFS_STRINGS_MAGIC),
        .length = cpu_to_le32(sizeof(struct ns_ffs_strings)),
        .str_count = cpu_to_le32(1),
        .lang_count = cpu_to_le32(1),
    },
    .lang0 = {
        .code = cpu_to_le16(0x0409),
        .str1 = STR_INTERFACE,
    },
};

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static ssize_t read_full(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_stop) return -1;
                continue;
            }
            return -1;
        }
        if (n == 0) return (ssize_t)got;
        got += (size_t)n;
    }
    return (ssize_t)got;
}

static ssize_t write_full(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                if (g_stop) return -1;
                continue;
            }
            return -1;
        }
        sent += (size_t)n;
    }
    return (ssize_t)sent;
}

static void *ep0_thread(void *arg) {
    int ep0 = *(int *)arg;
    struct usb_functionfs_event ev;
    while (!g_stop) {
        ssize_t n = read(ep0, &ev, sizeof(ev));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if ((size_t)n < sizeof(ev)) continue;
        if (ev.type == FUNCTIONFS_SETUP) {
            /* Stall unsupported vendor/class control transfers on Interface 5 */
            if (ev.u.setup.bRequestType & USB_DIR_IN) {
                ssize_t r = write(ep0, NULL, 0); (void)r;
            } else {
                ssize_t r = read(ep0, NULL, 0); (void)r;
            }
        }
    }
    return NULL;
}

struct hailo_ctx {
    bool loaded;
    hailo_vdevice vdev;
    hailo_hef hef;
    hailo_configured_network_group ng;
    hailo_activated_network_group ang;
    hailo_input_vstream in_vs;
    hailo_output_vstream out_vs;
    size_t in_bytes;
    size_t out_bytes;
};

static void hailo_unload(struct hailo_ctx *ctx) {
    if (!ctx->loaded) return;
    if (ctx->in_vs)  hailo_release_input_vstreams(&ctx->in_vs, 1);
    if (ctx->out_vs) hailo_release_output_vstreams(&ctx->out_vs, 1);
    if (ctx->ang)    hailo_deactivate_network_group(ctx->ang);
    if (ctx->hef)    hailo_release_hef(ctx->hef);
    if (ctx->vdev)   hailo_release_vdevice(ctx->vdev);
    memset(ctx, 0, sizeof(*ctx));
}

static hailo_status hailo_load_hef(struct hailo_ctx *ctx, const void *hef_data, size_t hef_size,
                                   struct ns_fast_model_info *info_out) {
    hailo_unload(ctx);

    hailo_vdevice_params_t vparams;
    hailo_status st = hailo_init_vdevice_params(&vparams);
    if (st != HAILO_SUCCESS) return st;
    vparams.device_count = 1;
    vparams.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_NONE;

    st = hailo_create_vdevice(&vparams, &ctx->vdev);
    if (st != HAILO_SUCCESS) return st;

    st = hailo_create_hef_buffer(&ctx->hef, hef_data, hef_size);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }

    hailo_configure_params_t cparams;
    memset(&cparams, 0, sizeof(cparams));
    st = hailo_init_configure_params_by_vdevice(ctx->hef, ctx->vdev, &cparams);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }

    size_t ng_count = 1;
    st = hailo_configure_vdevice(ctx->vdev, ctx->hef, &cparams, &ctx->ng, &ng_count);
    if (st != HAILO_SUCCESS || ng_count < 1) { hailo_unload(ctx); return st ? st : HAILO_INTERNAL_FAILURE; }

    hailo_input_vstream_params_by_name_t in_params[1];
    hailo_output_vstream_params_by_name_t out_params[1];
    size_t in_cnt = 1, out_cnt = 1;
    st = hailo_make_input_vstream_params(ctx->ng, false, HAILO_FORMAT_TYPE_AUTO, in_params, &in_cnt);
    if (st != HAILO_SUCCESS || in_cnt != 1) { hailo_unload(ctx); return st ? st : HAILO_INVALID_OPERATION; }
    st = hailo_make_output_vstream_params(ctx->ng, false, HAILO_FORMAT_TYPE_AUTO, out_params, &out_cnt);
    if (st != HAILO_SUCCESS || out_cnt != 1) { hailo_unload(ctx); return st ? st : HAILO_INVALID_OPERATION; }

    st = hailo_create_input_vstreams(ctx->ng, in_params, 1, &ctx->in_vs);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }
    st = hailo_create_output_vstreams(ctx->ng, out_params, 1, &ctx->out_vs);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }

    st = hailo_get_input_vstream_frame_size(ctx->in_vs, &ctx->in_bytes);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }
    st = hailo_get_output_vstream_frame_size(ctx->out_vs, &ctx->out_bytes);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }

    hailo_activate_network_group_params_t act_params;
    memset(&act_params, 0, sizeof(act_params));
    st = hailo_activate_network_group(ctx->ng, &act_params, &ctx->ang);
    if (st != HAILO_SUCCESS) { hailo_unload(ctx); return st; }

    ctx->loaded = true;
    info_out->in_bytes = (uint32_t)ctx->in_bytes;
    info_out->out_bytes = (uint32_t)ctx->out_bytes;
    info_out->num_inputs = 1;
    info_out->num_outputs = 1;
    return HAILO_SUCCESS;
}

static int ensure_buf(uint8_t **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    size_t al = ((need + ps - 1) / ps) * ps;
    void *p = NULL;
    if (posix_memalign(&p, ps, al ? al : ps) != 0) return -1;
    free(*buf);
    *buf = (uint8_t *)p;
    *cap = al;
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        hailo_vdevice_params_t vp;
        hailo_status st = hailo_init_vdevice_params(&vp);
        printf("ns_fast_dongle self-test OK: descs=%zuB strings=%zuB hdr=%zuB hailo_init_vdevice_params=%d\n",
               sizeof(g_descs), sizeof(g_strings), sizeof(struct ns_fast_hdr), (int)st);
        return (st == HAILO_SUCCESS) ? 0 : 1;
    }

    const char *ffs_dir = (argc >= 2) ? argv[1] : "/dev/ffs-ns-fast";
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    char path[256];
    snprintf(path, sizeof(path), "%s/ep0", ffs_dir);
    int ep0 = open(path, O_RDWR);
    if (ep0 < 0) {
        fprintf(stderr, "ns_fast_dongle: open(%s) failed: %s\n", path, strerror(errno));
        return 1;
    }

    if (write(ep0, &g_descs, sizeof(g_descs)) != (ssize_t)sizeof(g_descs)) {
        fprintf(stderr, "ns_fast_dongle: write descriptors failed: %s\n", strerror(errno));
        close(ep0);
        return 2;
    }
    if (write(ep0, &g_strings, sizeof(g_strings)) != (ssize_t)sizeof(g_strings)) {
        fprintf(stderr, "ns_fast_dongle: write strings failed: %s\n", strerror(errno));
        close(ep0);
        return 3;
    }

    pthread_t th;
    if (pthread_create(&th, NULL, ep0_thread, &ep0) != 0) {
        fprintf(stderr, "ns_fast_dongle: pthread_create failed\n");
        close(ep0);
        return 4;
    }

    snprintf(path, sizeof(path), "%s/ep1", ffs_dir);
    int ep_out = open(path, O_RDONLY);
    snprintf(path, sizeof(path), "%s/ep2", ffs_dir);
    int ep_in = open(path, O_WRONLY);
    if (ep_out < 0 || ep_in < 0) {
        fprintf(stderr, "ns_fast_dongle: open ep1/ep2 failed: %s\n", strerror(errno));
        g_stop = 1;
        close(ep0);
        return 5;
    }

    struct hailo_ctx hctx;
    memset(&hctx, 0, sizeof(hctx));

    uint8_t *rx_buf = NULL, *tx_buf = NULL;
    size_t rx_cap = 0, tx_cap = 0;
    ensure_buf(&rx_buf, &rx_cap, 1024 * 1024);
    ensure_buf(&tx_buf, &tx_cap, 1024 * 1024);

    while (!g_stop) {
        ssize_t n = read(ep_out, rx_buf, rx_cap);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            if (errno == ESHUTDOWN || errno == ENODEV) { usleep(10000); continue; }
            break;
        }
        if ((size_t)n < sizeof(struct ns_fast_hdr)) continue;

        struct ns_fast_hdr req;
        memcpy(&req, rx_buf, sizeof(req));
        if (req.magic != NS_FAST_MAGIC || req.payload_len > NS_FAST_MAX_PAYLOAD) {
            struct ns_fast_hdr rep = { NS_FAST_MAGIC, req.op, (uint16_t)EINVAL, req.seq, 0 };
            (void)write_full(ep_in, &rep, sizeof(rep));
            continue;
        }

        size_t total_need = sizeof(req) + req.payload_len;
        if (total_need > rx_cap) {
            /* Keep initial bytes, grow buffer, finish reading remaining payload */
            uint8_t *old = rx_buf;
            size_t have = (size_t)n;
            rx_buf = NULL;
            rx_cap = 0;
            if (ensure_buf(&rx_buf, &rx_cap, total_need) != 0) {
                rx_buf = old;
                struct ns_fast_hdr rep = { NS_FAST_MAGIC, req.op, (uint16_t)ENOMEM, req.seq, 0 };
                (void)write_full(ep_in, &rep, sizeof(rep));
                continue;
            }
            memcpy(rx_buf, old, have);
            free(old);
            if (have < total_need) {
                if (read_full(ep_out, rx_buf + have, total_need - have) != (ssize_t)(total_need - have)) {
                    continue;
                }
            }
        } else if ((size_t)n < total_need) {
            if (read_full(ep_out, rx_buf + n, total_need - (size_t)n) != (ssize_t)(total_need - (size_t)n)) {
                continue;
            }
        }

        uint8_t *req_payload = rx_buf + sizeof(req);
        struct ns_fast_hdr rep = { NS_FAST_MAGIC, req.op, 0, req.seq, 0 };

        switch (req.op) {
        case NS_OP_PING: {
            rep.payload_len = req.payload_len;
            if (ensure_buf(&tx_buf, &tx_cap, sizeof(rep) + rep.payload_len) == 0) {
                memcpy(tx_buf, &rep, sizeof(rep));
                if (rep.payload_len) memcpy(tx_buf + sizeof(rep), req_payload, rep.payload_len);
                (void)write_full(ep_in, tx_buf, sizeof(rep) + rep.payload_len);
            }
            break;
        }
        case NS_OP_LOAD_HEF: {
            struct ns_fast_model_info minfo;
            memset(&minfo, 0, sizeof(minfo));
            hailo_status st = hailo_load_hef(&hctx, req_payload, req.payload_len, &minfo);
            rep.status = (uint16_t)st;
            rep.payload_len = (st == HAILO_SUCCESS) ? (uint32_t)sizeof(minfo) : 0;
            ensure_buf(&tx_buf, &tx_cap, sizeof(rep) + rep.payload_len);
            memcpy(tx_buf, &rep, sizeof(rep));
            if (rep.payload_len) memcpy(tx_buf + sizeof(rep), &minfo, sizeof(minfo));
            (void)write_full(ep_in, tx_buf, sizeof(rep) + rep.payload_len);
            break;
        }
        case NS_OP_INFER: {
            if (!hctx.loaded || req.payload_len != hctx.in_bytes) {
                rep.status = (uint16_t)HAILO_INVALID_ARGUMENT;
                (void)write_full(ep_in, &rep, sizeof(rep));
                break;
            }
            ensure_buf(&tx_buf, &tx_cap, sizeof(rep) + hctx.out_bytes);
            hailo_status st = hailo_vstream_write_raw_buffer(hctx.in_vs, req_payload, hctx.in_bytes);
            if (st == HAILO_SUCCESS) {
                st = hailo_vstream_read_raw_buffer(hctx.out_vs, tx_buf + sizeof(rep), hctx.out_bytes);
            }
            rep.status = (uint16_t)st;
            rep.payload_len = (st == HAILO_SUCCESS) ? (uint32_t)hctx.out_bytes : 0;
            memcpy(tx_buf, &rep, sizeof(rep));
            (void)write_full(ep_in, tx_buf, sizeof(rep) + rep.payload_len);
            break;
        }
        case NS_OP_UNLOAD: {
            hailo_unload(&hctx);
            (void)write_full(ep_in, &rep, sizeof(rep));
            break;
        }
        case NS_OP_REBOOT: {
            (void)write_full(ep_in, &rep, sizeof(rep));
            sync();
            usleep(50000);
            reboot(RB_AUTOBOOT);
            break;
        }
        default: {
            rep.status = (uint16_t)ENOSYS;
            (void)write_full(ep_in, &rep, sizeof(rep));
            break;
        }
        }
    }

    hailo_unload(&hctx);
    free(rx_buf);
    free(tx_buf);
    close(ep_out);
    close(ep_in);
    close(ep0);
    pthread_join(th, NULL);
    return 0;
}
