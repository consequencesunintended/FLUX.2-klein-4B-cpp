// A small Mac app: type a prompt, optionally add a photo, get an image.
//
// The model is kept in ~/Library/Application Support/FLUX.2 klein. If there is none, the app downloads the original
// weights and converts them. Every result is saved to ~/Pictures/FLUX.2 klein.

#import <Cocoa/Cocoa.h>
#import <ImageIO/ImageIO.h>

#include "../common/app-common.h"
#include "flux2.h"
#include "image.h"

#include <cmath>
#include <memory>
#include <random>

struct outcome {
    std::string error;
    std::string times;  // how long each part of the image took
    std::string device; // what the image was computed on, e.g. "GPU: Apple M2"
    fs::path    image; // set after generating
    fs::path    model; // set after downloading
    bool        loaded = false; // set after loading the model to keep it in memory
};

static const int SIZES[] = { 512, 768, 1024 };

static NSString * ns(const std::string & s) {
    NSString * r = [NSString stringWithUTF8String:s.c_str()];
    return r ? r : @"";
}

static fs::path folder(NSSearchPathDirectory which) {
    NSString *     base = NSSearchPathForDirectoriesInDomains(which, NSUserDomainMask, YES).firstObject;
    const fs::path dir  = fs::path(base.fileSystemRepresentation) / "FLUX.2 klein";
    fs::create_directories(dir);
    return dir;
}
static fs::path model_dir() { return folder(NSApplicationSupportDirectory); }
static fs::path output_dir() { return folder(NSPicturesDirectory); }

// ---------------------------------------------------------------------------------------------------------------------
// images

// Reads any image format macOS knows, upright and on a white background
static image_u8 load_photo(NSURL * url) {
    image_u8         img;
    CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef) url, nullptr);
    NSDictionary *   opts   = @{
        (id) kCGImageSourceCreateThumbnailFromImageAlways : @YES,
        (id) kCGImageSourceCreateThumbnailWithTransform : @YES, // applies the rotation of phone photos
        (id) kCGImageSourceThumbnailMaxPixelSize : @4096,
    };
    CGImageRef image = source ? CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef) opts) : nullptr;
    if (source) {
        CFRelease(source);
    }
    if (!image) {
        return img;
    }
    const int            w = (int) CGImageGetWidth(image), h = (int) CGImageGetHeight(image);
    std::vector<uint8_t> rgba((size_t) w * h * 4);
    CGColorSpaceRef      space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef         ctx   = CGBitmapContextCreate(rgba.data(), w, h, 8, (size_t) w * 4, space,
                                                       (CGBitmapInfo) kCGImageAlphaNoneSkipLast);
    if (ctx) {
        CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, w, h));
        CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), image);
        img.w = w;
        img.h = h;
        img.rgb.resize((size_t) w * h * 3);
        for (size_t i = 0; i < (size_t) w * h; i++) {
            std::copy_n(&rgba[i * 4], 3, &img.rgb[i * 3]);
        }
        CGContextRelease(ctx);
    }
    CGColorSpaceRelease(space);
    CGImageRelease(image);
    return img;
}

static void save_png(const flux2_image & img, const fs::path & path) {
    const size_t      row      = (size_t) img.width * 3;
    CFDataRef         data     = CFDataCreate(nullptr, img.data, (CFIndex) (row * img.height));
    CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
    CGColorSpaceRef   space    = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGImageRef        image    = CGImageCreate(img.width, img.height, 8, 24, row, space, (CGBitmapInfo) kCGImageAlphaNone,
                                               provider, nullptr, false, kCGRenderingIntentDefault);
    NSURL *               url  = [NSURL fileURLWithPath:ns(path.string())];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef) url, CFSTR("public.png"), 1, nullptr);
    bool                  ok   = false;
    if (image && dest) {
        CGImageDestinationAddImage(dest, image, nullptr);
        ok = CGImageDestinationFinalize(dest);
    }
    if (dest) {
        CFRelease(dest);
    }
    CGImageRelease(image);
    CGColorSpaceRelease(space);
    CGDataProviderRelease(provider);
    CFRelease(data);
    if (!ok) {
        throw std::runtime_error("cannot write to " + path.string());
    }
}

// Shows an image as large as possible and takes dropped files
@interface PictureView : NSView
@property(nonatomic, strong) NSImage *  image;
@property(nonatomic, copy) NSString *   hint;
@property(nonatomic, copy) void (^onDrop)(NSURL *);
@end

@implementation PictureView
- (void)setImage:(NSImage *)image {
    _image            = image;
    self.needsDisplay = YES;
}
- (void)drawRect:(NSRect)dirty {
    const NSRect b = self.bounds;
    [NSColor.controlBackgroundColor setFill];
    NSRectFill(b);
    if (self.image && self.image.size.width > 0) {
        const NSSize  s     = self.image.size;
        const CGFloat scale = std::min(b.size.width / s.width, b.size.height / s.height);
        const NSSize  t     = NSMakeSize(s.width * scale, s.height * scale);
        [self.image drawInRect:NSMakeRect((b.size.width - t.width) / 2, (b.size.height - t.height) / 2, t.width, t.height)];
    } else if (self.hint) {
        NSDictionary * a = @{
            NSForegroundColorAttributeName : NSColor.secondaryLabelColor,
            NSFontAttributeName : [NSFont systemFontOfSize:NSFont.systemFontSize],
        };
        const NSSize s = [self.hint sizeWithAttributes:a];
        [self.hint drawAtPoint:NSMakePoint((b.size.width - s.width) / 2, (b.size.height - s.height) / 2) withAttributes:a];
    }
    [NSColor.separatorColor setStroke];
    [NSBezierPath strokeRect:NSInsetRect(b, 0.5, 0.5)];
}
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)info {
    return self.onDrop ? NSDragOperationCopy : NSDragOperationNone;
}
- (BOOL)performDragOperation:(id<NSDraggingInfo>)info {
    NSArray<NSURL *> * urls = [info.draggingPasteboard readObjectsForClasses:@[ NSURL.class ]
                                                                     options:@{ NSPasteboardURLReadingFileURLsOnlyKey : @YES }];
    if (urls.count == 0 || !self.onDrop) {
        return NO;
    }
    self.onDrop(urls.firstObject);
    return YES;
}
@end

// ---------------------------------------------------------------------------------------------------------------------
// model

static fs::path find_model() {
    NSString * chosen = [NSUserDefaults.standardUserDefaults stringForKey:@"model"];
    if (chosen && fs::exists(chosen.fileSystemRepresentation)) {
        return chosen.fileSystemRepresentation;
    }
    std::error_code ec;
    for (fs::directory_iterator it(model_dir(), ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() == ".gguf") {
            return it->path();
        }
    }
    return {};
}

static NSMutableSet<NSTask *> * g_downloads; // ended together with the app

// curl is part of macOS
static void fetch(const std::string & url, const fs::path & file, const std::string & range, const std::atomic<bool> & stop) {
    int code = 1;
    @autoreleasepool {
        NSMutableArray<NSString *> * args = [NSMutableArray array];
        for (const char * a : { CURL_ARGS }) {
            [args addObject:ns(a)];
        }
        if (!range.empty()) {
            [args addObjectsFromArray:@[ @"-r", ns(range) ]];
        }
        [args addObjectsFromArray:@[ @"-o", ns(file.string()), ns(url) ]];
        NSTask * task      = [NSTask new];
        task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/curl"];
        task.arguments     = args;
        @synchronized(g_downloads) {
            if (![task launchAndReturnError:nil]) {
                throw std::runtime_error("cannot start curl");
            }
            [g_downloads addObject:task];
        }
        while (task.running) {
            [NSThread sleepForTimeInterval:0.1];
            if (stop) {
                [task terminate];
            }
        }
        @synchronized(g_downloads) {
            [g_downloads removeObject:task];
        }
        code = task.terminationStatus;
    }
    if (code != 0) {
        throw std::runtime_error("the download was interrupted (curl error " + std::to_string(code) +
                                 "). Press the button again to continue where it stopped");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// window

@interface App : NSObject <NSApplicationDelegate, NSWindowDelegate>
- (void)showStatus:(NSString *)text;
@end

static App * g_app;

static void post_status(const std::string & text) {
    NSString * s = ns(text);
    if (getenv("FLUX2_APP_TEST")) {
        printf("%s\n", text.c_str());
        fflush(stdout);
    }
    dispatch_async(dispatch_get_main_queue(), ^{ [g_app showStatus:s]; });
}

// Only one background job runs at a time. It owns these while the app is busy, the window does otherwise
using context_ptr = std::unique_ptr<flux2_context, void (*)(flux2_context *)>;
static context_ptr g_ctx(nullptr, flux2_free); // set while the model is kept in memory
static run_log     g_log;

static void on_log(const char * text, void *) {
    const std::string s        = text;
    static const char prefix[] = "flux2: error: ";
    int               step = 0, steps = 0;
    g_log.read_times(text);
    if (getenv("FLUX2_APP_TEST")) {
        printf("%s", text);
        fflush(stdout);
    }
    if (s.rfind(prefix, 0) == 0) {
        g_log.error = s.substr(strlen(prefix));
        while (!g_log.error.empty() && g_log.error.back() == '\n') {
            g_log.error.pop_back();
        }
    } else if (s.rfind("using ", 0) == 0) {
        g_log.device = s.substr(6, s.find('\n') - 6);
    } else if (sscanf(text, " step %d/%d", &step, &steps) == 2) {
        post_status(step < steps ? "Creating the image: step " + std::to_string(step + 1) + " of " + std::to_string(steps)
                                 : std::string("Finishing the image..."));
    } else if (s.rfind("encode prompt:", 0) == 0) {
        post_status("Creating the image: step 1 of 4");
    }
}

static context_ptr open_model(const std::string & path) {
    flux2_context_params cp = flux2_context_default_params();
    cp.use_gpu              = true;
    cp.verbose              = true;
    cp.log_callback         = on_log;
    g_log                   = {};
    context_ptr ctx(flux2_init(path.c_str(), cp), flux2_free);
    if (!ctx) {
        throw std::runtime_error(g_log.error);
    }
    return ctx;
}

static void generate(const std::string & model, const std::string & prompt, image_u8 photo, int size, outcome & result) {
    // use the model that is in memory, or open it just for this image
    context_ptr     temporary(nullptr, flux2_free);
    flux2_context * ctx = g_ctx.get();
    if (!ctx) {
        temporary = open_model(model);
        ctx       = temporary.get();
    }
    const std::string device = g_log.device;
    g_log                    = {};
    g_log.device             = device;
    post_status("Reading the prompt...\nRunning on " + device);

    flux2_params p   = flux2_default_params();
    flux2_image  ref = {};
    p.prompt         = prompt.c_str();
    p.width          = size;
    p.height         = size;
    p.seed           = std::random_device {}();
    if (!photo.rgb.empty()) {
        // keep the shape of the photo, but limit its area to the chosen size
        const double scale = size / sqrt((double) photo.w * photo.h);
        if (scale < 1.0) {
            photo = image_resize_lanczos(photo, std::max(1, (int) (photo.w * scale)), std::max(1, (int) (photo.h * scale)));
        }
        ref            = { photo.w, photo.h, photo.rgb.data() };
        p.ref_images   = &ref;
        p.n_ref_images = 1;
        p.width        = 0; // same as the photo
        p.height       = 0;
    }
    flux2_image img = {};
    if (!flux2_generate(ctx, &p, &img)) {
        const std::string error = g_log.error.empty() ? "unknown error" : g_log.error;
        if (flux2_gpu_lost(ctx)) {
            g_ctx.reset(); // cannot be used any more, the next image starts with a new one
            throw std::runtime_error(error + ". Please try again, with a smaller size if it happens repeatedly");
        }
        throw std::runtime_error(error);
    }
    std::unique_ptr<flux2_image, void (*)(flux2_image *)> guard(&img, flux2_image_free);

    NSDateFormatter * f = [NSDateFormatter new];
    f.locale            = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat        = @"yyyy-MM-dd HH-mm-ss'.png'";
    result.image        = output_dir() / [f stringFromDate:NSDate.date].UTF8String;
    save_png(img, result.image);
    result.times  = g_log.times();
    result.device = g_log.device;
}

@implementation App {
    NSWindow *            _window;
    NSTextView *          _prompt;
    NSPopUpButton *       _size;
    NSButton *            _choosePhoto, *_removePhoto, *_generate, *_download, *_load, *_chooseModel, *_openFolder;
    NSTextField *         _status;
    NSProgressIndicator * _progress;
    PictureView *         _photoView, *_resultView;
    image_u8              _photo;
    fs::path              _model;
    BOOL                  _busy;
    NSMutableArray *      _test; // steps left of the automated test
    NSString *            _testDir;
}

- (NSButton *)button:(NSString *)title action:(SEL)action {
    NSButton * b = [NSButton buttonWithTitle:title target:self action:action];
    [b setContentHuggingPriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal];
    return b;
}

static NSStackView * row(NSArray<NSView *> * views) {
    NSStackView * s = [NSStackView stackViewWithViews:views];
    s.distribution  = NSStackViewDistributionFillEqually;
    s.spacing       = 8;
    return s;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    [self buildMenu];
    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1000, 720)
                                          styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                    NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title              = @"FLUX.2 klein";
    _window.contentMinSize     = NSMakeSize(720, 660);
    _window.delegate           = self;
    _window.releasedWhenClosed = NO;

    NSTextField * label = [NSTextField labelWithString:@"Describe the image, or how to change the photo:"];

    NSScrollView * scroll = [NSTextView scrollableTextView];
    scroll.borderType     = NSBezelBorder;
    _prompt               = (NSTextView *) scroll.documentView;
    _prompt.richText      = NO;
    _prompt.font          = [NSFont systemFontOfSize:NSFont.systemFontSize];
    _prompt.allowsUndo    = YES;
    _prompt.automaticQuoteSubstitutionEnabled = NO;
    _prompt.automaticDashSubstitutionEnabled  = NO;

    _choosePhoto = [self button:@"Choose photo..." action:@selector(choosePhoto:)];
    _removePhoto = [self button:@"Remove photo" action:@selector(removePhoto:)];

    __weak App * weak = self;
    void (^drop)(NSURL *) = ^(NSURL * url) { [weak usePhoto:url]; };
    _photoView            = [PictureView new];
    _photoView.hint       = @"No photo. Drop one here to edit it";
    _photoView.onDrop     = drop;
    _resultView           = [PictureView new];
    _resultView.hint      = @"The image will appear here";
    _resultView.onDrop    = drop;
    for (PictureView * v in @[ _photoView, _resultView ]) {
        [v registerForDraggedTypes:@[ NSPasteboardTypeFileURL ]];
        [v setContentHuggingPriority:1 forOrientation:NSLayoutConstraintOrientationVertical];
        [v setContentHuggingPriority:1 forOrientation:NSLayoutConstraintOrientationHorizontal];
    }

    _size = [NSPopUpButton new];
    for (int s : SIZES) {
        [_size addItemWithTitle:[NSString stringWithFormat:@"Size %d", s]];
    }
    _generate               = [self button:@"Create image" action:@selector(generate:)];
    _generate.keyEquivalent = @"\r";
    _generate.keyEquivalentModifierMask = NSEventModifierFlagCommand;
    _download               = [self button:@"Download model (16 GB)" action:@selector(download:)];
    _load                   = [self button:@"" action:@selector(load:)];
    _chooseModel            = [self button:@"Choose model..." action:@selector(chooseModel:)];
    _openFolder             = [self button:@"Open results" action:@selector(openFolder:)];
    _progress               = [NSProgressIndicator new];
    _progress.style         = NSProgressIndicatorStyleBar;
    _progress.indeterminate = YES;
    _status                 = [NSTextField wrappingLabelWithString:@""];
    _status.selectable      = YES;

    NSStackView * left = [NSStackView stackViewWithViews:@[
        label, scroll, row(@[ _choosePhoto, _removePhoto ]), _photoView, _size, _generate, _download, _load,
        row(@[ _chooseModel, _openFolder ]), _progress, _status
    ]];
    left.orientation = NSUserInterfaceLayoutOrientationVertical;
    left.alignment   = NSLayoutAttributeLeading;
    left.spacing     = 10;
    NSView * content = _window.contentView;
    for (NSView * v in @[ left, _resultView ]) {
        v.translatesAutoresizingMaskIntoConstraints = NO;
        [content addSubview:v];
    }
    for (NSView * v in left.arrangedSubviews) {
        [v.widthAnchor constraintEqualToAnchor:left.widthAnchor].active = YES;
    }
    [NSLayoutConstraint activateConstraints:@[
        [left.leadingAnchor constraintEqualToAnchor:content.leadingAnchor constant:14],
        [left.topAnchor constraintEqualToAnchor:content.topAnchor constant:14],
        [left.bottomAnchor constraintEqualToAnchor:content.bottomAnchor constant:-14],
        [left.widthAnchor constraintEqualToConstant:340],
        [scroll.heightAnchor constraintEqualToConstant:110],
        [_photoView.heightAnchor constraintGreaterThanOrEqualToConstant:80],
        [_status.heightAnchor constraintGreaterThanOrEqualToConstant:84],
        [_resultView.leadingAnchor constraintEqualToAnchor:left.trailingAnchor constant:14],
        [_resultView.trailingAnchor constraintEqualToAnchor:content.trailingAnchor constant:-14],
        [_resultView.topAnchor constraintEqualToAnchor:content.topAnchor constant:14],
        [_resultView.bottomAnchor constraintEqualToAnchor:content.bottomAnchor constant:-14],
    ]];

    _model = find_model();
    [self showStatus:_model.empty() ? @"The model has to be downloaded before the first use." : @"Ready."];
    [self updateControls];
    [_window center];
    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_prompt];
    [NSApp activateIgnoringOtherApps:YES];
    [self startTest];
}

- (void)buildMenu {
    NSMenu *     bar = [NSMenu new];
    NSMenuItem * a   = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenuItem * e   = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
    a.submenu        = [NSMenu new];
    [a.submenu addItemWithTitle:@"Hide" action:@selector(hide:) keyEquivalent:@"h"];
    [a.submenu addItemWithTitle:@"Quit FLUX.2 klein" action:@selector(terminate:) keyEquivalent:@"q"];
    // without these the keyboard shortcuts do not work in the prompt
    e.submenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [e.submenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [e.submenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [e.submenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [e.submenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [e.submenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    NSApp.mainMenu = bar;
}

- (void)showStatus:(NSString *)text {
    _status.stringValue = text;
}

- (void)updateControls {
    const BOOL has_model = !_model.empty(), loaded = !_busy && g_ctx;
    _generate.title      = _photo.rgb.empty() ? @"Create image" : @"Edit photo";
    _generate.hidden     = !has_model;
    _load.hidden         = !has_model;
    _download.hidden     = has_model;
    for (NSControl * c in @[ _generate, _download, _load, _choosePhoto, _size ]) {
        c.enabled = !_busy;
    }
    _removePhoto.enabled = !_busy && !_photo.rgb.empty();
    _chooseModel.enabled = !_busy && !loaded;
    if (!_busy) {
        _load.title = loaded ? @"Unload model (frees the memory)"
                             : [NSString stringWithFormat:@"Load model (keeps %.1f GB in memory)", size_of(_model) / 1e9];
    }
    _progress.hidden = !_busy;
    if (_busy) {
        [_progress startAnimation:nil];
    } else {
        [_progress stopAnimation:nil];
    }
}

- (void)start:(std::function<void(outcome &)>)work {
    _busy = YES;
    [self updateControls];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        // do not go to sleep or slow down meanwhile
        id<NSObject> activity = [NSProcessInfo.processInfo beginActivityWithOptions:NSActivityUserInitiated
                                                                             reason:@"creating an image"];
        auto r = std::make_shared<outcome>();
        @autoreleasepool {
            try {
                work(*r);
            } catch (const std::exception & e) {
                r->error = e.what();
            }
        }
        [NSProcessInfo.processInfo endActivity:activity];
        dispatch_async(dispatch_get_main_queue(), ^{ [self finish:*r]; });
    });
}

- (void)finish:(const outcome &)r {
    _busy = NO;
    if (!r.error.empty()) {
        [self showStatus:ns("Error: " + r.error)];
    } else if (!r.model.empty()) {
        _model = r.model;
        [self showStatus:@"The model is ready."];
    } else if (r.loaded) {
        [self showStatus:ns("The model is loaded and stays in memory.\nRunning on " + r.device)];
    } else {
        _resultView.image = [[NSImage alloc] initWithContentsOfFile:ns(r.image.string())];
        [self showStatus:ns("Saved as " + r.image.filename().string() + "\nMade on " + r.device + "\n" + r.times)];
    }
    [self updateControls];
    [self nextTest:!r.error.empty()];
}

- (void)usePhoto:(NSURL *)url {
    if (_busy) {
        return;
    }
    image_u8 photo = load_photo(url);
    if (photo.rgb.empty()) {
        [self showStatus:@"This file is not a photo that can be opened."];
        return;
    }
    _photo           = std::move(photo);
    _photoView.image = [[NSImage alloc] initWithContentsOfURL:url];
    [self updateControls];
}

- (void)choosePhoto:(id)sender {
    NSOpenPanel * p       = [NSOpenPanel openPanel];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    p.allowedFileTypes = @[ @"public.image" ];
#pragma clang diagnostic pop
    if ([p runModal] == NSModalResponseOK) {
        [self usePhoto:p.URL];
    }
}

- (void)removePhoto:(id)sender {
    _photo           = {};
    _photoView.image = nil;
    [self updateControls];
}

- (void)chooseModel:(id)sender {
    NSOpenPanel * p = [NSOpenPanel openPanel];
    p.message       = @"Choose a model made with flux2-convert (.gguf)";
    if ([p runModal] == NSModalResponseOK) {
        if (![p.URL.pathExtension.lowercaseString isEqualToString:@"gguf"]) {
            [self showStatus:@"The model has to be a .gguf file."];
            return;
        }
        _model = p.URL.fileSystemRepresentation;
        [NSUserDefaults.standardUserDefaults setObject:p.URL.path forKey:@"model"];
        [self showStatus:ns("Model: " + _model.filename().string())];
        [self updateControls];
    }
}

- (void)openFolder:(id)sender {
    [NSWorkspace.sharedWorkspace openURL:[NSURL fileURLWithPath:ns(output_dir().string())]];
}

- (void)download:(id)sender {
    [self showStatus:@"Starting the download..."];
    [self start:[](outcome & r) { r.model = download_model(model_dir(), fetch, post_status); }];
}

- (void)load:(id)sender {
    if (g_ctx) {
        g_ctx.reset();
        [self showStatus:@"The model is unloaded."];
        [self updateControls];
        return;
    }
    [self start:[path = _model.string()](outcome & r) {
        post_status("Loading the model...");
        context_ptr ctx = open_model(path);
        if (!flux2_load(ctx.get())) {
            throw std::runtime_error(g_log.error + ". There may not be enough memory to keep the model loaded. Creating "
                                                   "images without loading it first needs less");
        }
        g_ctx    = std::move(ctx);
        r.loaded = true;
        r.device = g_log.device;
    }];
}

- (void)generate:(id)sender {
    const std::string prompt = [_prompt.string stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet]
                                   .precomposedStringWithCanonicalMapping.UTF8String;
    if (prompt.empty()) {
        [self showStatus:@"Please type a prompt first."];
        return;
    }
    [self start:[model = _model.string(), prompt, photo = _photo, size = SIZES[_size.indexOfSelectedItem]](outcome & r) {
        generate(model, prompt, photo, size, r);
    }];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)app {
    return YES;
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    @synchronized(g_downloads) {
        for (NSTask * task in g_downloads) {
            [task terminate];
        }
    }
    if (_busy) {
        _exit(0); // the computation cannot be interrupted in an orderly way
    }
    g_ctx.reset();
}

// ---------------------------------------------------------------------------------------------------------------------
// Automated test, see .github/workflows/mac.yml. FLUX2_APP_TEST is a folder for pictures of the window,
// FLUX2_APP_PHOTO a photo to open. With a model it loads it, creates an image, edits the photo and unloads the model.

- (void)startTest {
    const char * dir = getenv("FLUX2_APP_TEST"), *photo = getenv("FLUX2_APP_PHOTO");
    if (!dir) {
        return;
    }
    _testDir = ns(dir);
    _test    = [NSMutableArray array];
    if (!_model.empty()) {
        [_test addObjectsFromArray:@[ @"load", @"create", @"edit", @"unload" ]];
    } else if (getenv("FLUX2_APP_TEST_DOWNLOAD")) {
        [_test addObject:@"download"];
    }
    if (photo) {
        [self usePhoto:[NSURL fileURLWithPath:ns(photo)]];
    }
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        [self snapshot:@"start"];
        [self nextTest:self->_photo.rgb.empty()];
    });
}

- (void)snapshot:(NSString *)name {
    NSView *           v   = _window.contentView;
    NSBitmapImageRep * rep = [v bitmapImageRepForCachingDisplayInRect:v.bounds];
    [v cacheDisplayInRect:v.bounds toBitmapImageRep:rep];
    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}]
        writeToFile:[_testDir stringByAppendingFormat:@"/%@.png", name]
         atomically:YES];
    printf("[%s] %s | button: %s\n", name.UTF8String, _status.stringValue.UTF8String, _generate.title.UTF8String);
    fflush(stdout);
}

- (void)nextTest:(BOOL)failed {
    if (!_test) {
        return;
    }
    static NSString * last = nil;
    if (last) {
        [self snapshot:last];
    }
    if (failed || _test.count == 0) {
        g_ctx.reset();
        exit(failed ? 1 : 0);
    }
    last = _test.firstObject;
    [_test removeObjectAtIndex:0];
    if ([last isEqualToString:@"download"]) {
        [self download:nil];
    } else if ([last isEqualToString:@"load"]) {
        [self load:nil];
    } else if ([last isEqualToString:@"unload"]) {
        [self load:nil];
        [self nextTest:g_ctx != nullptr];
    } else {
        static image_u8 photo;
        if ([last isEqualToString:@"create"]) {
            photo          = _photo;
            _photo         = {};
            _prompt.string = @"A red fox sitting in fresh snow, photo";
        } else {
            _photo         = photo;
            _prompt.string = @"Make it a watercolor painting";
        }
        [self generate:nil];
    }
}
@end

int main() {
    @autoreleasepool {
        NSApplication * app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        g_app               = [App new];
        g_downloads         = [NSMutableSet set];
        app.delegate        = g_app;
        [app run];
    }
    return 0;
}
