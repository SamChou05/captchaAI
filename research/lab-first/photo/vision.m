#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <stdio.h>

// Extract the full-screen descriptor separately for each content-addressed image.
// Reuse the request so the framework can reuse its model across images.
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        NSString *file = [NSString stringWithUTF8String:argv[1]];
        NSString *folder = [NSString stringWithUTF8String:argv[2]];
        NSError *error = nil;
        NSString *input = [NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:&error];
        if (!input) { NSLog(@"%@",error); return 2; }
        VNGenerateImageFeaturePrintRequest *request = [VNGenerateImageFeaturePrintRequest new];
        request.revision = VNGenerateImageFeaturePrintRequestRevision2;
        request.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFill;
        NSUInteger n = 0;
        for (NSString *path in [input componentsSeparatedByString:@"\n"]) {
            @autoreleasepool {
                if (path.length == 0) continue;
                NSString *dest = [folder stringByAppendingPathComponent:path.lastPathComponent.stringByDeletingPathExtension];
                dest = [dest stringByAppendingPathExtension:@"f32"];
                if ([[NSFileManager defaultManager] fileExistsAtPath:dest]) continue;
                VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:[NSURL fileURLWithPath:path] options:@{}];
                if (![handler performRequests:@[request] error:&error]) {
                    NSLog(@"%@: %@",path,error); return 1;
                }
                VNFeaturePrintObservation *obs = request.results.firstObject;
                if (!obs || obs.elementType != VNElementTypeFloat || ![obs.data writeToFile:dest atomically:YES]) {
                    NSLog(@"invalid feature or write failed for %@",path); return 1;
                }
                if (++n % 100 == 0) fprintf(stderr, "%lu images\n",(unsigned long)n);
            }
        }
        fprintf(stderr,"%lu features computed\n",(unsigned long)n);
    }
}
