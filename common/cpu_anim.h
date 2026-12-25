/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * NVIDIA Corporation and its licensors retain all intellectual property and
 * proprietary rights in and to this software and related documentation.
 * Any use, reproduction, disclosure, or distribution of this software
 * and related documentation without an express license agreement from
 * NVIDIA Corporation is strictly prohibited.
 *
 * Please refer to the applicable NVIDIA end user license agreement (EULA)
 * associated with this source code for terms and conditions that govern
 * your use of this NVIDIA software.
 *
 */


#ifndef __CPU_ANIM_H__
#define __CPU_ANIM_H__

#include <stdio.h>
#include <stdlib.h>

#ifndef CUDA_BY_EXAMPLE_HEADLESS
#include "gl_helper.h"
#endif

#include <iostream>

static inline const char* cpu_anim_getenv( const char *name ) {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)
    const char *val = getenv( name );
#pragma warning(pop)
    return val;
#else
    return getenv( name );
#endif
}

static inline void cpu_anim_write_ppm( const char *filename,
                                       const unsigned char *rgba,
                                       int width, int height ) {
    FILE *fp = NULL;
#ifdef _MSC_VER
    if (fopen_s( &fp, filename, "wb" ) != 0) fp = NULL;
#else
    fp = fopen( filename, "wb" );
#endif
    if (!fp) {
        fprintf( stderr, "Failed to open %s for writing\n", filename );
        return;
    }
    fprintf( fp, "P6\n%d %d\n255\n", width, height );
    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            const unsigned char *px = rgba + ((size_t)y * width + x) * 4;
            unsigned char rgb[3] = { px[0], px[1], px[2] };
            fwrite( rgb, 1, 3, fp );
        }
    }
    fclose( fp );
}

struct CPUAnimBitmap {
    unsigned char    *pixels;
    int     width, height;
    void    *dataBlock;
    void (*fAnim)(void*,int);
    void (*animExit)(void*);
    void (*clickDrag)(void*,int,int,int,int);
    int     dragStartX, dragStartY;

    CPUAnimBitmap( int w, int h, void *d = NULL ) {
        width = w;
        height = h;
        pixels = new unsigned char[(size_t)width * height * 4];
        dataBlock = d;
        fAnim = NULL;
        animExit = NULL;
        clickDrag = NULL;
    }

    ~CPUAnimBitmap() {
        delete [] pixels;
    }

    unsigned char* get_ptr( void ) const   { return pixels; }
    long image_size( void ) const { return width * height * 4; }

    void click_drag( void (*f)(void*,int,int,int,int)) {
        clickDrag = f;
    }

    void run_headless( void (*f)(void*,int), void(*e)(void*),
                       const char *outPath, const char *framePrefix ) {
        fAnim = f;
        animExit = e;
        int frames = 1;
        const char *framesEnv = cpu_anim_getenv( "CUDA_EXAMPLE_FRAMES" );
        if (framesEnv && framesEnv[0] != '\0') {
            int parsed = atoi( framesEnv );
            if (parsed > 0) frames = parsed;
        }
        int stride = 1;
        const char *strideEnv = cpu_anim_getenv( "CUDA_EXAMPLE_FRAME_STRIDE" );
        if (strideEnv && strideEnv[0] != '\0') {
            int parsed = atoi( strideEnv );
            if (parsed > 0) stride = parsed;
        }

        int saved = 0;
        for (int tick = 1; tick <= frames; ++tick) {
            fAnim( dataBlock, tick );
            if (framePrefix && framePrefix[0] != '\0' && ((tick - 1) % stride == 0)) {
                char pathBuf[512];
                snprintf( pathBuf, sizeof(pathBuf), "%s_%04d.ppm", framePrefix, ++saved );
                cpu_anim_write_ppm( pathBuf, pixels, width, height );
            }
        }
        if (outPath && outPath[0] != '\0') {
            cpu_anim_write_ppm( outPath, pixels, width, height );
            printf( "Saved final frame (%d) to %s (%dx%d)\n", frames, outPath, width, height );
        } else if (saved > 0) {
            printf( "Saved %d animation frames with prefix %s (%dx%d)\n",
                    saved, framePrefix, width, height );
        }
        if (animExit != NULL)
            animExit( dataBlock );
    }

    void anim_and_exit( void (*f)(void*,int), void(*e)(void*) ) {
        const char *outPath = cpu_anim_getenv( "CUDA_EXAMPLE_OUTPUT" );
        const char *framePrefix = cpu_anim_getenv( "CUDA_EXAMPLE_FRAME_PREFIX" );
#ifdef CUDA_BY_EXAMPLE_HEADLESS
        if ((!outPath || outPath[0] == '\0') && (!framePrefix || framePrefix[0] == '\0'))
            outPath = "output.ppm";
        run_headless( f, e, outPath, framePrefix );
        return;
#else
        if ((outPath && outPath[0] != '\0') || (framePrefix && framePrefix[0] != '\0')) {
            run_headless( f, e, outPath, framePrefix );
            return;
        }
        CPUAnimBitmap**   bitmap = get_bitmap_ptr();
        *bitmap = this;
        fAnim = f;
        animExit = e;
        // a bug in the Windows GLUT implementation prevents us from
        // passing zero arguments to glutInit()
        int c=1;
        char dummy_arg[] = "";
        char* dummy = dummy_arg;
        glutInit( &c, &dummy );
        glutInitDisplayMode( GLUT_DOUBLE | GLUT_RGBA );
        glutInitWindowSize( width, height );
        glutCreateWindow( "bitmap" );
        glutKeyboardFunc(Key);
        glutDisplayFunc(Draw);
        if (clickDrag != NULL)
            glutMouseFunc( mouse_func );
        glutIdleFunc( idle_func );
        glutMainLoop();
#endif
    }

#ifndef CUDA_BY_EXAMPLE_HEADLESS
    // static method used for glut callbacks
    static CPUAnimBitmap** get_bitmap_ptr( void ) {
        static CPUAnimBitmap*   gBitmap;
        return &gBitmap;
    }

    // static method used for glut callbacks
    static void mouse_func( int button, int state,
                            int mx, int my ) {
        if (button == GLUT_LEFT_BUTTON) {
            CPUAnimBitmap*   bitmap = *(get_bitmap_ptr());
            if (state == GLUT_DOWN) {
                bitmap->dragStartX = mx;
                bitmap->dragStartY = my;
            } else if (state == GLUT_UP) {
                bitmap->clickDrag( bitmap->dataBlock,
                                   bitmap->dragStartX,
                                   bitmap->dragStartY,
                                   mx, my );
            }
        }
    }

    // static method used for glut callbacks
    static void idle_func( void ) {
        static int ticks = 1;
        CPUAnimBitmap*   bitmap = *(get_bitmap_ptr());
        bitmap->fAnim( bitmap->dataBlock, ticks++ );
        glutPostRedisplay();
    }

    // static method used for glut callbacks
    static void Key(unsigned char key, int x, int y) {
        switch (key) {
            case 27:
                CPUAnimBitmap*   bitmap = *(get_bitmap_ptr());
                bitmap->animExit( bitmap->dataBlock );
                //delete bitmap;
                exit(0);
        }
    }

    // static method used for glut callbacks
    static void Draw( void ) {
        CPUAnimBitmap*   bitmap = *(get_bitmap_ptr());
        glClearColor( 0.0, 0.0, 0.0, 1.0 );
        glClear( GL_COLOR_BUFFER_BIT );
        glDrawPixels( bitmap->width, bitmap->height, GL_RGBA, GL_UNSIGNED_BYTE, bitmap->pixels );
        glutSwapBuffers();
    }
#endif
};


#endif  // __CPU_ANIM_H__
